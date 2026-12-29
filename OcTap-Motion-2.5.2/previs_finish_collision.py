"""Scan evaluated shells and verify continuous collision repairs."""

from collections import Counter
from functools import lru_cache
from itertools import combinations

import numpy as np

_ARM_PARTS = ('upper_arm', 'forearm', 'hand', 'palm')
_TORSO = {'hips', 'spine', 'chest', 'upper_chest', 'neck', 'head'}
_SUPPORT_WORDS = ('座', '椅', '床', '车', '桌', '台阶', '栈桥', '架桥', 'seat', 'chair',
                  'sofa', 'bench', 'bed', 'vehicle', 'table', 'desk', 'stairs', 'platform',
                  'bridge', 'catwalk', 'stair', 'support', 'floor', 'ground')


def _part(name):
    for prefix in ('DEF-', 'DEF_', 'ORG-'):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _arm_side(name):
    name = _part(name).casefold()
    for side, short in (('left', 'l'), ('right', 'r')):
        if name.startswith(side+'_') and name.endswith(_ARM_PARTS):
            return side
        if name.endswith('.'+short) and name[:-2].endswith(_ARM_PARTS):
            return side
    return None


def _torso(name):
    return _part(name).split('.')[0] in _TORSO


def _distal_polygon(vertices, distances):
    """Clip an upper-arm triangle at the end of its attached shoulder region."""
    kept = []
    for index, current in enumerate(vertices):
        previous = vertices[index-1]
        a, b = distances[index-1], distances[index]
        if (a >= 0) != (b >= 0):
            kept.append(previous+(current-previous)*(a/(a-b)))
        if b >= 0:
            kept.append(current)
    return kept


def _distal_arm_hit(rig, side, part, torso, arm_face, trunk_face):
    arm = _part(part).casefold().removesuffix('.l').removesuffix('.r')
    if not arm.endswith('upper_arm') or _part(torso).split('.')[0] == 'head':
        return True
    from mathutils.bvhtree import BVHTree

    # The reference shell gives its trunk faces to hips and hangs the arm
    # from a collar. Treat the mesh attachment as a seam even though those
    # dominant deform names are not direct bone neighbours.
    bones = rig.pose.bones
    suffix = '.L' if side == 'left' else '.R'
    upper = bones.get(side+'_upper_arm') or bones.get('DEF-upper_arm'+suffix)
    lower = bones.get(side+'_forearm') or bones.get('DEF-forearm'+suffix)
    if not upper or not lower:
        return True
    start, elbow = np.asarray(rig.matrix_world @ upper.head), np.asarray(rig.matrix_world @ lower.head)
    vector = elbow-start
    length = np.linalg.norm(vector)
    if length < .02:
        return True
    cutoff = min(.12, length*.42)
    points = np.asarray(arm_face)
    distances = (points-start) @ (vector/length) - cutoff
    if min(distances) >= 0:
        return True
    trimmed = _distal_polygon(points, distances)
    if len(trimmed) < 3:
        return False
    distal = BVHTree.FromPolygons([tuple(point) for point in trimmed], [list(range(len(trimmed)))])
    trunk = BVHTree.FromPolygons(trunk_face, [(0, 1, 2)], all_triangles=True)
    return bool(distal.overlap(trunk))

def _support_piece(obj):
    from .agent_contact_review import _support

    labels = ' '.join(str(obj.get(key, '')) for key in ('octap_set_asset', 'octap_blockout_id',
                      'octap_scene_part_kind', 'octap_scene_part_fallback'))
    label = (obj.name+' '+labels).casefold()
    if _support(obj) or any(word in label for word in _SUPPORT_WORDS):
        return True
    return any(obj.get(key) for key in ('octap_previs_stationary_seat', 'octap_previs_seat_actor',
                                       'octap_support_surface', 'octap_seat_layout'))


def _stage_candidate(obj, key):
    from .agent_set_review import _assigned_shots

    return (obj.type == 'MESH' and key in _assigned_shots(obj)
            and bool(obj.get('octap_blockout_id') or obj.get('octap_set_asset'))
            and not _support_piece(obj))


def _movable_stage(obj, key):
    from .agent_set_review import _assigned_shots

    return (_stage_candidate(obj, key) and _assigned_shots(obj) == [key]
            and bool(obj.get('octap_blockout_owner') and obj.get('octap_blockout_id'))
            and not obj.get('octap_scene_asset_source_frames') and not obj.get('octap_scene_part_kind')
            and not obj.get('octap_scene_part_fallback') and _editable(obj))


def _editable(obj):
    anim = obj.animation_data
    return (not obj.library and not obj.parent and not obj.constraints
            and not (anim and (anim.nla_tracks or anim.drivers or anim.action and anim.action.users > 1))
            and not obj.get('octap_custom_character'))


def _stage_clearance(stage, body):
    """Four horizontal displacements separating evaluated AABBs by four millimetres."""
    return np.maximum((body[1, 0]-stage[0, 0], stage[1, 0]-body[0, 0],
                       body[1, 1]-stage[0, 1], stage[1, 1]-body[0, 1]), 0.) + .004


def _touching_bounds(left, right):
    return not ((left[1] < right[0]) | (right[1] < left[0])).any()


def _evaluated_bounds(obj, graph):
    from mathutils import Vector

    target = obj.evaluated_get(graph)
    points = np.asarray([target.matrix_world @ Vector(corner) for corner in target.bound_box])
    return np.stack((points.min(axis=0), points.max(axis=0)))

@lru_cache(maxsize=24)
def _closed_indices(faces, vertex_count):
    from .previs_contact_shells import _components

    blocks = []
    for indices, _, closed in _components(faces):
        if not closed or len(indices)<4:
            return ()
        blocks.append(np.asarray(indices, dtype=int))
    if sum(map(len, blocks)) != vertex_count:
        return ()
    return tuple(blocks)


def _excludes_containment(first, second):
    """Prove separation only after the triangle test found no surface crossing.

    A nearest face at a corner need not face an exterior point. A connected
    part entirely enclosed in another closed part must fit inside that part's
    bounds on all axes. Inconclusive or open meshes keep the original test.
    """
    bounds=[]
    for surface in (first,second):
        if len(surface)<4 or not 1<=len(surface[3])<=4096:
            return False
        indices=_closed_indices(tuple(map(tuple,surface[3])),len(surface[1]))
        if not indices or len(indices)>128:
            return False
        vertices=np.asarray(surface[1])
        if not np.isfinite(vertices).all():
            return False
        blocks=[vertices[ids] for ids in indices]
        bounds.append((np.stack([p.min(0) for p in blocks]),np.stack([p.max(0) for p in blocks])))
    for (lo,hi),(outer_lo,outer_hi) in (bounds,bounds[::-1]):
        if np.any(((lo[:,None]>=outer_lo-1.e-5)&(hi[:,None]<=outer_hi+1.e-5)).all(axis=-1)):
            return False
    return True


def _overlap(a, b, *, exposure=None, stage=False):
    left, right = a[2], b[2]
    if not _touching_bounds(left, right):
        return False, 0.
    intersects = bool(exposure.overlap(a[0], b[0]) if exposure is not None else a[0].overlap(b[0]))
    depth = 0.
    # Surface intersections can miss a hand or a duplicate entirely inside a
    # shell. Test both directions and allow a zero-depth coincident surface.
    for own, other in ((a, b), (b, a)):
        for point in own[1]:
            if not all(other[2][0, j] <= point[j] <= other[2][1, j] for j in range(3)):
                continue
            nearest, normal, _, distance = other[0].find_nearest(point)
            if nearest is not None and (point - nearest).dot(normal) < -1.e-5:
                depth = max(depth, distance)
    if stage and not intersects and depth>0. and _excludes_containment(a,b):
        return False, 0.
    return intersects or depth > 0., depth


class _FaceGroups:
    """Label faces of one evaluated surface, local to the current exposure."""

    def __init__(self, obj, faces, graph):
        self.faces = faces
        self.groups = {group.index: group.name for group in obj.vertex_groups}
        self.vertices = obj.evaluated_get(graph).data.vertices
        self.weights = {}
        self.parts = {}

    def __getitem__(self, face):
        if face not in self.parts:
            scores = {}
            for index in self.faces[face]:
                if index not in self.weights:
                    self.weights[index] = [(name, weight.weight) for weight in self.vertices[index].groups
                                           if (name := self.groups.get(weight.group))]
                # Preserve accumulation order and the first-seen winner of ties.
                for part, value in self.weights[index]:
                    scores[part] = scores.get(part, 0.) + value
            self.parts[face] = max(scores, key=scores.get) if scores else ''
        return self.parts[face]


def _surface_groups(obj, faces, graph):
    groups = _FaceGroups(obj, faces, graph)
    return [groups[i] for i in range(len(faces))]


def _capsules_may_touch(first, second):
    """Conservative vertical capsules enclosing the current skin bounds."""
    a,b = first.mean(0), second.mean(0)
    radius = (np.linalg.norm(first[1,:2]-first[0,:2]) +
              np.linalg.norm(second[1,:2]-second[0,:2]))*.5
    vertical = max(0., first[0,2]-second[1,2], second[0,2]-first[1,2])
    return np.hypot(np.linalg.norm(a[:2]-b[:2]), vertical) <= radius


def _closed_parts(obj, surface, graph, cache):
    from . import previs_contact_shells as shells

    if obj not in cache:
        faces = surface[3]
        names = _surface_groups(obj, faces, graph)
        groups = {tuple(sorted(face)): name for face,name in zip(faces,names)}
        cache[obj] = [(indices, topology, closed, Counter(
            groups[tuple(sorted(indices[i] for i in face))] for face in topology).most_common(1)[0][0],
            sorted({tuple(sorted((a,b))) for face in topology for a,b in zip(face, (*face[1:],face[0]))}))
            for indices,topology,closed in shells._components(faces)]
    vertices = np.asarray(surface[1])
    result = []
    for indices,topology,closed,name,edges in cache[obj]:
        points = vertices[indices]
        result.append(dict(vertices=points, bounds=np.stack((points.min(0),points.max(0))),
                           topology=topology, edges=edges, closed=closed, part=name))
    return result


def _shell_candidates(first, second):
    """Batch deepest's first bounds check, in its original nested-loop order."""
    if not first or not second:
        return
    # Only batch homogeneous bounds created by _closed_parts. Keep unusual
    # inputs and large disconnected meshes on the original bounded-memory path.
    dtype = getattr(first[0]['bounds'],'dtype',None)
    if (len(first)*len(second)>65536 or dtype not in (np.float32,np.float64)
            or any(getattr(part['bounds'],'dtype',None)!=dtype for row in (first,second) for part in row)):
        for a in first:
            for b in second:
                yield a,b
        return
    left = np.stack([part['bounds'] for part in first])
    right = np.stack([part['bounds'] for part in second])
    # Keep these exact operations in sync with previs_contact_shells._bounds_intersect.
    low = np.maximum(left[:,None,0],right[None,:,0])
    high = np.minimum(left[:,None,1],right[None,:,1])
    for i,j in zip(*np.nonzero((high>low+1.e-6).all(axis=2))):
        yield first[i],second[j]


def _contact_depth(first, second, contact):
    from . import previs_contact_shells as shells

    limits = {'body': .020, 'arm': .040} if contact else {'body': .0005, 'arm': .0005}
    peaks, conflicts = dict.fromkeys(limits, 0.), []
    for a,b in _shell_candidates(first,second):
        names = [x['part'] for x in (a,b)]
        arm = [_arm_side(name) is not None for name in names]
        allowed = all(arm) or (any(arm) and _torso(names[arm.index(False)])
                                and _part(names[arm.index(False)]).split('.')[0] != 'head')
        region = 'arm' if allowed else 'body'
        depth = shells.deepest(a,b)
        peaks[region] = max(peaks[region], depth)
        if depth > limits[region]:
            conflicts.append((a,b))
    return peaks, conflicts


def _contact_pair(shot, left, right, frame):
    ids = {str(left['id']), str(right['id'])}
    for group in shot.get('contact_groups', ()):
        members = {str(member) for member in group['members']}
        regions = group.get('construction_ranges') or (
            group.get('contact_range', group.get('hold_range', (0, shot['end']-shot['first']))),)
        if ids.issubset(members) and any(a <= frame-shot['first']-1 < b for a,b in regions):
            return True
    return False


def scan(context, cast, data, *, frames_by_shot=None):
    from .agent_restore_animation import _ContactExposure, _contacts
    from . import previs_collision_group as groupsolver

    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe
    by_cut = {}
    cameras = {}
    for camera, rig, shot, actor in cast:
        if rig.animation_data and rig.animation_data.action:
            by_cut.setdefault(str(shot['id']), []).append((rig, shot, actor))
            cameras[str(shot['id'])] = camera
    report = {}
    try:
        for key, members in by_cut.items():
            shot = members[0][1]
            actors = {rig: actor for rig, _, actor in members}
            camera = cameras[key]
            source_tracks = groupsolver.source_boxes(shot, {rig.name: actor for rig,actor in actors.items()}, data['fps'])
            meshes = {rig: [obj for obj in rig.children_recursive if obj.type == 'MESH'
                             and obj.find_armature() == rig] for rig in actors}
            props = {obj for obj in scene.objects if _stage_candidate(obj, key)}
            lookup = {obj.name: obj for obj in props | {mesh for group in meshes.values() for mesh in group}}
            owner = {obj: rig for rig, group in meshes.items() for obj in group}
            rows, skipped, shell_parts = [], [], {}
            frames = (range(shot['first']+1, shot['end']+1) if frames_by_shot is None
                      else sorted(map(int,frames_by_shot.get(key, ()))))
            for frame in frames:
                scene.frame_set(frame)
                exposure = _ContactExposure(context)
                graph = exposure.graph
                visible = [rig for rig in actors if not rig.hide_render and rig.visible_get()]
                surfaces = {obj: surface for rig in visible for obj in meshes[rig] if not obj.hide_render
                            and (surface := exposure.evaluated_surface(obj)) is not None}
                clouds = {rig: np.concatenate([np.asarray(surfaces[obj][1]) for obj in meshes[rig] if obj in surfaces])
                          for rig in visible if any(obj in surfaces for obj in meshes[rig])}
                boxes = {rig: np.stack((points.min(0),points.max(0))) for rig,points in clouds.items()}
                contact_pairs = {}
                for a, b in combinations(visible, 2):
                    if a not in boxes or b not in boxes or not _capsules_may_touch(boxes[a],boxes[b]):
                        continue
                    depth, touched = 0., False
                    pairs = [(surfaces[x], surfaces[y]) for x in meshes[a] for y in meshes[b]
                             if x in surfaces and y in surfaces]
                    for x, y in pairs:
                        hit, penetration = _overlap(x, y, exposure=exposure)
                        depth, touched = max(depth, penetration), touched or hit
                    contact = _contact_pair(shot, actors[a], actors[b], frame)
                    contact_depths, conflicts, excessive = {}, [], touched and (not contact or depth>.020)
                    if touched:
                        parts = [[part for obj in meshes[rig] if obj in surfaces
                                  for part in _closed_parts(obj, surfaces[obj], graph, shell_parts)]
                                 for rig in (a,b)]
                        if parts[0] and parts[1] and all(x['closed'] for x in parts[0]+parts[1]):
                            contact_depths, conflicts = _contact_depth(*parts, contact)
                            excessive = bool(conflicts)
                    if excessive:
                        centre = np.asarray(tuple(b.matrix_world @ b.pose.bones['hips'].head)
                                            if 'hips' in b.pose.bones else tuple(b.location))
                        source_root = np.asarray(a.matrix_world @ a.pose.bones['hips'].head
                                                 if 'hips' in a.pose.bones else a.location)[:2]
                        centre = centre[:2]
                        delta = centre-source_root
                        axis = delta / max(np.linalg.norm(delta), 1.e-8)
                        if np.linalg.norm(axis) < .9:
                            axis = np.array([1., 0.])
                        # Project evaluated body extents onto the separation axis.
                        limits = [np.concatenate([np.asarray(surfaces[obj][1])[:, :2] @ axis
                                   for obj in meshes[rig] if obj in surfaces]) for rig in (a, b)]
                        clearance = max(0., limits[0].max() - limits[1].min()) + .004
                        row = dict(kind='pair', frame=frame, objects=[a.name, b.name],
                                   contact=contact, penetration_m=round(depth, 5),
                                   clearance_m=round(float(clearance), 5), direction=axis.tolist())
                        if contact_depths:
                            row['contact_shell_depths_m'] = contact_depths
                            row['penetration_m'] = max(contact_depths.values())
                        if not contact and conflicts:
                            row['crossing_arms'] = sorted({(rig.name,side)
                                for pair in conflicts for rig,part in zip((a,b),pair)
                                if (side:=_arm_side(part['part']))})
                        if camera is not None:
                            eye = np.asarray(camera.matrix_world.translation)[:2]
                            view = (source_root+centre)*.5-eye
                            view /= max(1.e-8, np.linalg.norm(view))
                            if np.linalg.norm(view) < .9:
                                view = -np.asarray(camera.matrix_world.to_3x3().col[2])[:2]
                                view /= max(1.e-8, np.linalg.norm(view))
                            extents = [clouds[rig][:,:2]@view for rig in (a,b)]
                            evidence = [source_tracks.get(rig.name) for rig in (a,b)]
                            tick = frame-shot['first']-1
                            front = groupsolver.source_front(*(values[tick] if values is not None else None
                                                               for values in evidence))
                            clearances = [float(max(0.,extents[i].max()-extents[1-i].min())+.008)
                                          for i in (0,1)]
                            local = clearances
                            if conflicts:
                                local = [float(max(0., max(
                                    (pair[i]['vertices'][:,:2]@view).max()
                                    -(pair[1-i]['vertices'][:,:2]@view).min() for pair in conflicts))+.008)
                                    for i in (0,1)]
                            row.update(view_axis=view.tolist(), source_front=front,
                                       view_depth_difference_m=float((centre-source_root)@view),
                                       view_clearances_m=clearances, local_view_clearances_m=local)
                        rows.append(row)
                        if contact:
                            row['limbs'] = []
                            contact_pairs[frozenset((a, b))] = row
                # Reuse the review's per-triangle seam exclusions. Retain
                # each moving arm separately so its whole run can be repaired.
                groups, stage_surfaces = {}, {}
                stage_boxes = {obj: _evaluated_bounds(obj, graph) for obj in props
                               if not obj.hide_render and obj.visible_get()}
                for rig in visible:
                    if not any(mesh in surfaces for mesh in meshes[rig]):
                        skipped.append(dict(frame=frame, actor=rig.name, reason='missing_evaluated_skin'))
                        continue
                    try:
                        overlaps = _contacts(context, rig, exposure=exposure)
                    except ValueError as exc:
                        skipped.append(dict(frame=frame, actor=rig.name, reason=str(exc)))
                        continue
                    sides, hits = set(), set()
                    for left, own_face, right, other_face in overlaps:
                        obj, target = lookup.get(left), lookup.get(right)
                        if target in props:
                            hits.add(target)
                        if target not in surfaces or obj not in surfaces:
                            continue
                        other = owner.get(target)
                        pair = contact_pairs.get(frozenset((rig, other))) if other != rig else None
                        if other != rig and pair is None:
                            continue
                        for mesh in (obj, target):
                            if mesh not in groups:
                                groups[mesh] = _FaceGroups(mesh, surfaces[mesh][3], graph)
                        a, b = groups[obj][own_face], groups[target][other_face]
                        first_side, second_side = _arm_side(a), _arm_side(b)
                        if pair is not None:
                            name = _part(a).casefold().removesuffix('.l').removesuffix('.r')
                            member = [rig.name, first_side]
                            if first_side and name.endswith(('forearm', 'hand', 'palm')) and _torso(b):
                                if member not in pair['limbs']:
                                    pair['limbs'].append(member)
                            continue
                        if first_side and _torso(b) or second_side and _torso(a):
                            first_face = [surfaces[obj][1][index] for index in surfaces[obj][3][own_face]]
                            second_face = [surfaces[target][1][index] for index in surfaces[target][3][other_face]]
                            if first_side and _distal_arm_hit(rig, first_side, a, b, first_face, second_face):
                                sides.add(first_side)
                            elif second_side and _distal_arm_hit(rig, second_side, b, a, second_face, first_face):
                                sides.add(second_side)
                    for side in sorted(sides):
                        rows.append(dict(kind='self', frame=frame, objects=[rig.name], side=side))
                    body_boxes = np.asarray([surfaces[mesh][2] for mesh in meshes[rig] if mesh in surfaces])
                    body = np.stack((body_boxes[:, 0].min(0), body_boxes[:, 1].max(0)))
                    for obj, bounds in sorted(stage_boxes.items(), key=lambda item: item[0].name):
                        if obj not in hits and not _touching_bounds(bounds, body):
                            continue
                        if obj not in stage_surfaces:
                            stage_surfaces[obj] = exposure.evaluated_surface(obj)
                        surface = stage_surfaces[obj]
                        if surface is None:
                            skipped.append(dict(frame=frame, actor=rig.name, reason='missing_evaluated_set_geometry'))
                            continue
                        if obj in hits or any(_overlap(surfaces[mesh], surface, exposure=exposure, stage=True)[0]
                                              for mesh in meshes[rig] if mesh in surfaces):
                            rows.append(dict(kind='set', frame=frame, objects=[rig.name, obj.name],
                                             clearance_candidates_m=_stage_clearance(surface[2], body).tolist()))
            report[key] = dict(first=shot['first']+1, last=shot['end'], contacts=rows, unmeasured=skipped)
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
    return report


def _position_keys(scene, obj, first, changes):
    from mathutils import Vector
    from .compat import action_curves

    keys = {}
    for i, move in enumerate(changes):
        if np.linalg.norm(move) <= 1.e-7:
            continue
        frame = first + i
        scene.frame_set(frame)
        keys[frame] = obj.delta_location + Vector((*move, 0.))
    for frame in sorted(set(keys) | {f + d for f in keys for d in (-1, 1)
                                    if first <= f + d < first + len(changes)}):
        if frame not in keys:
            scene.frame_set(frame)
            keys[frame] = obj.delta_location.copy()
    for frame, value in sorted(keys.items()):
        obj.delta_location = value
        obj.keyframe_insert('delta_location', frame=frame, group='接触检查')
    if keys:
        anim = obj.animation_data
        for curve in action_curves(anim.action, anim.action_slot, require_slot=True):
            if curve.data_path == 'delta_location':
                for point in curve.keyframe_points:
                    if point.co.x in keys:
                        point.interpolation = 'LINEAR'


def _envelope(first, last, start, end, fade):
    ticks = np.arange(first, last+1)
    distance = np.maximum(np.maximum(start-ticks, ticks-end), 0)
    weight = np.clip(1-distance/fade, 0., 1.)
    return weight*weight*(3-2*weight)


def _runs(frames, fade):
    ordered = np.asarray(sorted(set(frames)), int)
    return [run for run in np.split(ordered, np.flatnonzero(np.diff(ordered) > 2*fade)+1) if len(run)]


def _cast_contact_runs(rows, fade):
    """Join overlapping repair windows only through a shared participant."""
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    last = {}
    for index in sorted(parent, key=lambda i: rows[i]['frame']):
        frame = rows[index]['frame']
        for name in rows[index]['objects']:
            previous = last.get(name)
            # Earlier contacts of this actor are either connected through
            # the last one or too far away to overlap the current window.
            if previous is not None and frame-rows[previous]['frame'] <= 2*fade:
                parent[root(index)] = root(previous)
            last[name] = index
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(root(index), []).append(row)
    return sorted(groups.values(), key=lambda group: min(row['frame'] for row in group))


def _cast_plans(report, poses, owned, fade, *, force=False):
    from . import previs_collision_group as groupsolver

    changes, operations = {}, []
    for cut, shot in report.items():
        rows = [row for row in shot['contacts'] if row['kind']=='pair' and not row['contact']
                and 'view_axis' in row]
        # Independent crowds cannot extend another pair's correction or
        # rotate its view axis. The final displacement/speed cap and the
        # evaluated-surface rescan still cover all participants together.
        for contacts in _cast_contact_runs(rows, fade):
            start = min(row['frame'] for row in contacts)
            end = max(row['frame'] for row in contacts)
            view = np.median([row['view_axis'] for row in contacts], axis=0)
            view /= max(.0001, np.linalg.norm(view))
            if np.linalg.norm(view) < .90:
                view = np.asarray(contacts[len(contacts)//2]['view_axis'])
            pairs = {}
            for row in contacts:
                adjusted = dict(row)
                agreement = max(.45, float(view @ row['view_axis']))
                clearance = row['view_clearances_m'] if force else row.get(
                    'local_view_clearances_m',row['view_clearances_m'])
                adjusted['view_clearances_m'] = np.asarray(clearance)/agreement
                if force:
                    adjusted['view_clearances_m'] += .025
                pairs.setdefault(tuple(row['objects']), []).append(adjusted)
            edges = groupsolver.ordered_edges(pairs)
            names = {name for a,b,_,_ in edges for name in (a,b)}
            fixed = {name for name in names if not _editable(poses[name]) or
                     any(start <= frame <= end for frame in owned.get(name, ()))}
            # An observed foreground performer should keep more of its own
            # trajectory when the back performer has room along the view ray.
            weights = {name: 1.+sum(a==name and witness=='source_overlap'
                                    for a,_,_,witness in edges) for name in names}
            offsets, unresolved = groupsolver.depth_offsets(edges, fixed=fixed, weights=weights)
            if not any(abs(value)>1.e-5 for value in offsets.values()):
                continue
            # Widen a fallback's plateau so the original crossing cannot
            # simply move into the first few exposures of the easing ramp.
            reserve = fade//2 if force else 0
            fade_weights = _envelope(shot['first'], shot['last'], start-reserve, end+reserve, fade)
            for name,value in offsets.items():
                if abs(value) > 1.e-5:
                    weights = fade_weights.copy()
                    frames = np.arange(shot['first'],shot['last']+1)
                    for locked in owned.get(name, ()):
                        low = max(0,locked-fade-shot['first'])
                        high = min(len(frames),locked+fade-shot['first']+1)
                        release = np.minimum(1.,abs(frames[low:high]-locked)/fade)
                        weights[low:high] = np.minimum(weights[low:high],release**2*(3.-2.*release))
                    volume = weights[:,None]*(view*value)
                    changes.setdefault((cut,poses[name]),np.zeros_like(volume))[:] += volume
            operations.append(dict(shot=cut, objects=sorted(names), first=start, last=end,
                                   method='full_depth_clearance' if force else 'simultaneous_view_depth',
                                   axis=view.tolist(), offsets_m=offsets,
                                   order=[dict(front=a,back=b,source=witness) for a,b,_,witness in edges],
                                   blocked=[list(row) for row in unresolved]))
    return changes, operations



def _bound_cast_changes(keys, entries, previous, proposed, fps):
    """Limit outsize requests locally before enforcing the full cast limit."""
    from .previs_collision_group import bound_corrections

    # Combine windows sharing a rig because the speed limit is temporal.
    components = []
    for row in entries:
        members = set(row['objects'])
        separate = []
        for group in components:
            if members & group:
                members.update(group)
            else:
                separate.append(group)
        components = separate + [members]
    indices = {rig.name: i for i, (_,rig) in enumerate(keys)}
    if len(components)>1 or (components and not indices.keys() <= components[0]):
        # A large new correction should not consume the entire first pass
        # at the expense of another group's already solved contacts.
        target = previous.copy()
        for group in components:
            ids = [i for name,i in indices.items() if name in group]
            if ids:
                target[ids] = bound_corrections(previous[ids],proposed[ids],fps)
        proposed = target-previous
    return bound_corrections(previous,proposed,fps)


def _cast_components(rigs):
    from . import previs_contact_shells as shells

    meshes = {rig: [o for o in rig.children_recursive if o.type=='MESH' and o.find_armature()==rig]
              for rig in rigs}
    cache = {}
    def components(rig,graph):
        parts = []
        for obj in meshes[rig]:
            if obj.hide_render:
                continue
            current = obj.evaluated_get(graph)
            mesh = current.data
            if obj not in cache:
                chunks = list(shells._components([tuple(f.vertices) for f in mesh.polygons]))
                if not chunks or not all(closed for _,_,closed in chunks):
                    return []
                cache[obj] = (len(mesh.vertices),[idx for idx,_,_ in chunks])
            length,indices = cache[obj]
            if length!=len(mesh.vertices) or len(indices)>64:
                return []
            vertices = np.empty(length*3,np.float32)
            mesh.vertices.foreach_get('co',vertices)
            world = np.asarray(current.matrix_world)
            points = vertices.reshape(-1,3) @ world[:3,:3].T + world[:3,3]
            parts.extend(points[i] for i in indices)
        return parts
    return components

def _record_sample(samples, tick, bounds, view, delta, vote):
    # Interpolation on a held exposure can still change the surface. Cover
    # every evaluated shape but let the single source image vote only once.
    if tick in samples:
        prior, view, delta, vote = samples[tick]
        bounds = np.concatenate((prior, bounds), axis=0)
    samples[tick] = bounds, view, delta, vote


def _continuous_dyad(context, cast, data, cut, shot, locks):
    """Carry one physical clearance path across all linked detector segments."""
    from . import previs_collision_group as solver

    members = [item for item in cast if str(item[2]['id'])==cut]
    if not members or data.get('block_model')!='REFERENCE':
        return {},[]
    camera,_,info,_ = members[0]
    event = info.get('occlusion_relink') or {}
    if event.get('policy')!='paired_appearance_and_contact' or not event.get('routes') or info.get('contact_groups') or info.get('held_props'):
        return {},[]
    if any(info.get(k) for k in ('cutaway_gaps','cut_frames','cutaways','detail','insert')):
        return {},[]
    actors = {rig.name:a for _,rig,_,a in members}
    keys = sorted({str(a['id']) for a in actors.values()})
    if len(keys)!=2 or len(members)<=2 or len(actors)!=len(members):
        return {},[]
    if any(c!=camera or not _editable(r) or locks.get(r.name) for c,r,_,_ in members):
        return {},[]
    if not any(row['kind']=='pair' and not row['contact'] for row in shot['contacts']):
        return {},[]
    count = shot['last']-shot['first']+1
    fps = data['fps']
    if not 3<=count<=3600 or not 1<=fps<=60:
        return {},[]
    source = solver.source_boxes(info,actors,fps)
    components = _cast_components(r for _,r,_,_ in members)
    samples,visible = {},[]
    repeats = set(info.get('repeated_exposures',()))
    tick = -1
    clock = []
    for i in range(count):
        context.scene.frame_set(shot['first']+i)
        live = [r for _,r,_,_ in members if not r.hide_render and r.visible_get()]
        pair = {str(actors[r.name]['id']): r for r in live}
        if len(pair)!=len(live):
            return {},[]
        if i==0 or i not in repeats or pair.keys()!=visible[-1].keys():
            tick += 1
        clock.append(tick)
        visible.append(pair)
        if len(pair)!=2:
            continue
        a,b = (pair[k] for k in keys)
        graph = context.evaluated_depsgraph_get()
        left,right = components(a,graph),components(b,graph)
        if not left or not right:
            return {},[]
        roots = np.asarray([rig.matrix_world@rig.pose.bones['hips'].head for rig in (a,b)])[:,:2]
        view = roots.mean(0)-np.asarray(camera.matrix_world.translation)[:2]
        view /= max(np.linalg.norm(view),1.e-8)
        vote = solver.source_front(*(source[r.name][i] if r.name in source else None for r in (a,b)))
        _record_sample(samples,tick,solver.shell_constraints(left,right),view,roots[1]-roots[0],vote)
    if len(samples)<3:
        return {},[]
    path = solver.pair_path(samples,tick+1,fps)[clock]
    changes = _route_changes(cut,visible,keys,path)
    if not changes:
        return {},[]
    return changes,[dict(shot=cut,objects=sorted(r.name for _,r in changes),
                         first=shot['first'],last=shot['last'],method='continuous_identity_clearance',
                         relative_peak_m=float(np.linalg.norm(path,axis=1).max()),
                         relative_speed_m_s=float(np.linalg.norm(np.diff(path,axis=0),axis=1).max()*fps))]


def _route_changes(cut, visible, keys, path):
    changes = {}
    for i, pair in enumerate(visible):
        for key, sign in zip(keys,(-.5,.5)):
            if key in pair and np.any(path[i]):
                owner = cut,pair[key]
                if owner not in changes:
                    changes[owner] = np.zeros_like(path)
                changes[owner][i] = sign*path[i]
    return changes


def _verify_hold(context, cast, data, cut, before, repairs, rejected):
    from . import previs_inferred_contact as hold
    undo = []
    committed = False
    try:
        entry = hold.finish(context,cast,data,undo=undo)
        if not entry:
            return before
        frames = {cut:set(range(entry['first']-1,entry['last']+2))}
        after = scan(context,cast,data,frames_by_shot=frames)
        prior = _contacts_at(before,frames)
        current = _contacts_at(after,frames)
        if (not current.keys()<=prior.keys() or
                any(depth>prior[k]+.001 for k,depth in current.items()) or
                not _missing_at(after,frames)<=_missing_at(before,frames)):
            rejected.append(dict(entry,rollback='inferred_contact_changed_surfaces'))
            return before
        checked = _replace_checked(before,after,frames)
        repairs.append(entry)
        committed = True
        return checked
    finally:
        if undo and not committed:
            hold.rollback(context,undo)


def _merged_partner_path(context, cast, data, cut, shot, locks):
    """Evaluate a close pass continuously across a change of detector owner."""
    from . import previs_collision_group as solver
    from .previs_source_joints import inferred_partner_slice

    members = [item for item in cast if str(item[2]['id']) == cut]
    if not members:
        return {}, []
    camera, _, source_shot, _ = members[0]
    event = (source_shot.get('occlusion_relink') or {}).get('inferred_partner')
    if not event or not all(k in event for k in ('actor','partner')):
        return {}, []
    keys = tuple(str(event[k]) for k in ('actor','partner'))
    if any(str(c.name)!=str(camera.name) for c,_,_,_ in members):
        return {}, []
    count = shot['last'] - shot['first'] + 1
    spans = [inferred_partner_slice(a,count) for _,_,_,a in members if str(a['id'])==keys[0]]
    spans = [span for span in spans if span.stop>span.start]
    if len(spans)!=1 or keys[0]==keys[1]:
        return {}, []
    start = shot['first'] + spans[0].start
    end = shot['first'] + spans[0].stop - 1
    fps = data['fps']
    margin = int(np.ceil(fps*.95))
    low, high = max(shot['first'],start-margin),min(shot['last'],end+margin)
    if not any(r['kind']=='pair' and not r['contact'] and start<=r['frame']<=end
               for r in shot['contacts']):
        return {}, []
    actors = {rig.name:a for _,rig,_,a in members}
    source = solver.source_boxes(source_shot,actors,fps)
    components = _cast_components(r for _,r,_,_ in members)
    samples, seen = {}, []
    for frame in range(low,high+1):
        context.scene.frame_set(frame)
        live = [r for _,r,_,_ in members if not r.hide_render and r.visible_get()]
        pair = {str(actors[r.name]['id']):r for r in live}
        if len(live)!=2 or set(pair)!=set(keys):
            return {}, []
        a,b = [pair[k] for k in keys]
        if any(not _editable(r) or frame in locks.get(r.name,()) for r in live):
            return {}, []
        graph = context.evaluated_depsgraph_get()
        left,right = components(a,graph),components(b,graph)
        if not left or not right:
            return {}, []
        roots = np.asarray([rig.matrix_world @ rig.pose.bones['hips'].head for rig in (a,b)])[:,:2]
        axis = roots.mean(0)-np.asarray(camera.matrix_world.translation)[:2]
        axis /= max(np.linalg.norm(axis),1.e-8)
        tick = frame-shot['first']
        vote = solver.source_front(*(source[r.name][tick] if r.name in source else None for r in (a,b)))
        samples[frame-low] = solver.shell_constraints(left,right),axis,roots[1]-roots[0],vote
        seen.append((a,b))
    path = solver.pair_path(samples,len(seen),fps,locked=(0,len(seen)-1))
    if not np.any(path):
        return {}, []
    changes = {}
    for i, pair in enumerate(seen):
        for rig,sign in zip(pair,(-.5,.5)):
            key = cut,rig
            if key not in changes:
                changes[key] = np.zeros((count,2))
            changes[key][low-shot['first']+i] = sign*path[i]
    return changes,[dict(shot=cut,objects=sorted(r.name for _,r in changes),first=low,last=high,
                         method='paired_identity_clearance',
                         relative_peak_m=float(np.linalg.norm(path,axis=1).max()),
                         relative_speed_m_s=float(np.linalg.norm(np.diff(path,axis=0),axis=1).max()*fps))]


def _crossing_paths(context, cast, data, cut, shot, locks):
    """Find a joint lateral/depth route when one depth plateau cannot fit.

    A continuous interval with three competing actors belongs to the cast
    solver. Do not solve such an interval by ordering independent pairs.
    """
    from . import previs_collision_group as solver

    fps = data['fps']
    rows = [row for row in shot['contacts'] if row['kind']=='pair' and not row['contact']
            and 'view_axis' in row]
    if not rows:
        return {}, []
    # Keep already successful short passes on the existing depth route.
    if not any(max(row['local_view_clearances_m'])>.6 for row in rows):
        return {}, []
    members = [item for item in cast if str(item[2]['id'])==cut]
    rigs = {rig.name:rig for _,rig,_,_ in members}
    camera,_,source_shot,_ = members[0]
    actors = {rig.name:a for _,rig,_,a in members}
    source = solver.source_boxes(source_shot,actors,fps)
    components = _cast_components(rigs.values())

    changes,operations = {},[]
    pad = int(np.ceil(.65*fps))+2
    for run in _runs([row['frame'] for row in rows],pad):
        start,end = int(run[0]),int(run[-1])
        pairs = {tuple(r['objects']) for r in rows if start<=r['frame']<=end}
        if len(pairs)!=1:
            return {},[]
        names = next(iter(pairs))
        a,b = (rigs[n] for n in names)
        if not _editable(a) or not _editable(b):
            return {},[]
        low,high = max(shot['first'],start-pad),min(shot['last'],end+pad)
        if any(low<=f<=high for n in names for f in locks.get(n,())):
            return {},[]
        count = high-low+1
        fixed = set()
        if low>shot['first']:fixed.add(0)
        if high<shot['last']:fixed.add(count-1)
        samples = {}
        for i in range(count):
            context.scene.frame_set(low+i)
            if any(ob.hide_render or not ob.visible_get() for ob in (a,b)):
                continue
            if any(not ob.hide_render and ob.visible_get() for ob in rigs.values() if ob not in (a,b)):
                return {},[]
            graph = context.evaluated_depsgraph_get()
            left,right = components(a,graph),components(b,graph)
            if not left or not right:
                return {},[]
            roots = np.asarray([rig.matrix_world @ rig.pose.bones['hips'].head for rig in (a,b)])[:,:2]
            view = roots.mean(0)-np.asarray(camera.matrix_world.translation)[:2]
            view /= max(np.linalg.norm(view),1.e-8)
            tick = low+i-shot['first']
            vote = solver.source_front(*(source[n][tick] if n in source else None for n in names))
            samples[i] = solver.shell_constraints(left,right),view,roots[1]-roots[0],vote
        path = solver.pair_path(samples,count,fps,locked=fixed)
        if not np.any(path):
            continue
        for rig,sign in ((a,-.5),(b,.5)):
            change = changes.setdefault((cut,rig),np.zeros((shot['last']-shot['first']+1,2)))
            change[low-shot['first']:high-shot['first']+1] = path*sign
        operations.append(dict(shot=cut,objects=list(names),first=start,last=end,
                               method='continuous_shell_clearance',
                               relative_peak_m=float(np.linalg.norm(path,axis=1).max()),
                               relative_speed_m_s=float(np.linalg.norm(np.diff(path,axis=0),axis=1).max(initial=0)*fps)))
    return changes,operations



def _crossing_arms(scene, report, poses, fade, locks, *, linked=None):
    """Fold the arm implicated most often, keeping its elbow bend intact."""
    from .previs_block_motion import align
    from .previs_sole_guard import _local_quaternions

    plans,entries = {},[]
    for cut,shot in report.items():
        rows = [r for r in shot['contacts'] if r.get('crossing_arms')]
        for run in _runs([r['frame'] for r in rows],fade):
            start,end = int(run[0]),int(run[-1])
            if end-start>2*fade:
                continue
            contacts = [r for r in rows if start<=r['frame']<=end]
            counts = Counter(tuple(member) for r in contacts for member in r['crossing_arms'])
            (name,side),_ = counts.most_common(1)[0]
            rig = poses[name]
            if not _editable(rig) or not rig.animation_data.action_slot:
                continue
            shoulder = rig.pose.bones.get(side+'_upper_arm')
            elbow = rig.pose.bones.get(side+'_forearm')
            if (not shoulder or not elbow or not shoulder.parent or shoulder.constraints
                    or shoulder.rotation_mode!='QUATERNION'):
                continue
            axes = [np.array([*r['direction'],0.])*(-1 if r['objects'][0]==name else 1)
                    for r in contacts if (name,side) in map(tuple,r['crossing_arms'])]
            retreat = np.median(axes,axis=0)
            length = np.linalg.norm(retreat)
            if length<.5 or any(start-fade<=f<=end+fade for f in locks.get(name,())):
                continue
            # Bias the elbow upwards as it clears the other chest. Rotating
            # the entire chain leaves the distal relative rotations alone.
            retreat /= length
            retreat[2] = 1.
            weights = _envelope(shot['first'],shot['last'],start,end,fade)
            if linked:
                for tick in sorted(linked.get('repeated_exposures',())):
                    if 0<tick<len(weights):
                        weights[tick] = weights[tick-1]
            seq = {}
            for i in np.flatnonzero(weights):
                f = int(i+shot['first'])
                scene.frame_set(f)
                if rig.hide_render:
                    continue
                arm = np.array(rig.matrix_world@elbow.head-rig.matrix_world@shoulder.head)
                if np.linalg.norm(arm)<.02:
                    continue
                reach = min(.25,.82*np.linalg.norm(arm))
                turn = align(arm.copy(),arm+retreat*reach*weights[i])
                quat = next(_local_quaternions(rig,[shoulder],[turn]))
                if linked:
                    # A shallow brush after whole-cast clearance needs only
                    # a small fraction of an ordinary arm fold.
                    depth = max(c.get('penetration_m',0.) for c in contacts)
                    amount = min(.25,max(.075,depth/max(.02,reach)))
                    quat = shoulder.rotation_quaternion.slerp(quat,amount)
                seq[f] = (tuple(shoulder.rotation_quaternion),tuple(quat))
            if seq:
                plans.setdefault((cut,rig),{}).setdefault(shoulder.name,{}).update(seq)
                entries.append(dict(shot=cut,objects=[name],first=start,last=end,side=side,
                                    method='fold_crossing_arm'))
    return plans,entries


def _apply_cast_plans(context, cast, data, before, plans):
    affected = {}
    for (cut,obj), values in plans.items():
        first,last = before[cut]['first'],before[cut]['last']
        affected.setdefault(cut,set()).update(
            first+i+d for i in np.flatnonzero(np.linalg.norm(values,axis=1)>1.e-7)
            for d in (-1,0,1) if first<=first+i+d<=last)
        _position_keys(context.scene,obj,first,values)
    return _replace_checked(before, scan(context,cast,data,frames_by_shot=affected), affected)


def _set_plans(scene, report, fade):
    axes = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    changes, operations = {}, []
    for cut, shot in report.items():
        entries = {}
        for row in shot['contacts']:
            if row['kind'] == 'set':
                entries.setdefault(row['objects'][1], {}).setdefault(row['frame'], []).append(row)
        for name, frames in entries.items():
            target = scene.objects.get(name)
            if not target or not _movable_stage(target, cut):
                continue
            first, last = shot['first'], shot['last']
            for run in _runs(frames, fade):
                rows = [row for frame in run for row in frames[frame]]
                cap = np.asarray([row['clearance_candidates_m'] for row in rows]).max(axis=0)
                choice = int(cap.argmin())
                if cap[choice] > .35:
                    continue
                shift = axes[choice]*cap[choice]
                start, end = int(run[0]), int(run[-1])
                volume = _envelope(first, last, start, end, fade)[:, None]*shift
                operations.append(dict(shot=cut, objects=[target.name], first=start, last=end,
                                       method='move_non_support_set', offset_m=shift.tolist()))
                changes.setdefault((cut, target), np.zeros_like(volume))[:] += volume
    return changes, operations


def _contacts_at(report, affected):
    return {(cut, row['kind'], row['frame'], tuple(sorted(row['objects'])), row.get('side')):
            row.get('penetration_m', 0.)
            for cut, frames in affected.items() for row in report.get(cut, {}).get('contacts', ())
            if row['frame'] in frames}


def _missing_at(report, affected):
    return {(cut, row['frame'], row['actor']) for cut, frames in affected.items()
            for row in report.get(cut, {}).get('unmeasured', ()) if row['frame'] in frames}


def _accept(before, after, affected):
    prior, candidate = _contacts_at(before, affected), _contacts_at(after, affected)
    return (candidate.keys() < prior.keys()
            and all(depth <= prior[key]+.001 for key, depth in candidate.items())
            and _missing_at(after, affected) <= _missing_at(before, affected))


def _replace_checked(before, after, affected):
    result = dict(before)
    for cut, frames in affected.items():
        record = dict(before[cut])
        current = after[cut]
        for field in ('contacts', 'unmeasured'):
            rows = [row for row in record[field] if row['frame'] not in frames] + current[field]
            record[field] = sorted(rows, key=lambda row: row['frame'])
        result[cut] = record
    return result


def _source_errors(scene, cast, windows, data):
    from bpy_extras.object_utils import world_to_camera_view
    from .previs_source_joints import observations

    # Read only independent visible points. Preserve the original gesture
    # whenever there is an observed wrist, elbow, shoulder or hip.
    mapped = ((5, 'left_upper_arm'), (6, 'right_upper_arm'), (7, 'left_forearm'),
              (8, 'right_forearm'), (9, 'left_hand'), (10, 'right_hand'),
              (11, 'left_thigh'), (12, 'right_thigh'))
    size = np.array([data['width'], data['height']])
    graph = {}
    for camera, rig, shot, actor in cast:
        frames = windows.get((str(shot['id']), rig.name))
        if not frames:
            continue
        evidence = observations(shot, actor, size, data['fps'])
        lower = int(shot['first'])+1
        for frame in sorted(frames):
            local = frame-lower
            if not 0 <= local < len(evidence):
                continue
            scene.frame_set(frame)
            for index, name in mapped:
                x, y, confidence = evidence[local, index]
                bone = rig.pose.bones.get(name)
                if (bone is None or rig.hide_render or not np.isfinite((x, y, confidence)).all()
                        or confidence < .65 or not 0 <= x < size[0] or not 0 <= y < size[1]):
                    continue
                result = world_to_camera_view(scene, camera, rig.matrix_world @ bone.head)
                graph[rig.name, frame, index] = (float(np.linalg.norm((np.array([result.x, 1-result.y])*size)-(x, y)))
                                                 if result.z > .001 else np.inf)
    return graph


def _projection_passes(before, after, height, fps):
    groups = {}
    for key, error in before.items():
        groups.setdefault((key[0], int((key[1]-1)/fps)), []).append((error, after.get(key, np.inf)))
    return all(np.isfinite(values).all() and (np.median(values, axis=0)[1] <=
               np.median(values, axis=0)[0]+.01*height) for values in groups.values())


def _arm_on_floor(hip, shoulder, elbow, wrist, floor):
    """Only limit an arm beside a low, near-horizontal trunk on a measured surface."""
    if floor is None:
        return False
    points = np.array([hip,shoulder,elbow,wrist])
    gaps = points[:,2]-floor.at(points)
    return (np.isfinite(gaps).all() and np.ptp(points[:,2]-gaps)<.01
            and abs(shoulder[2]-hip[2])<.24
            and max(gaps[:2])<.36 and min(gaps[2:])<.20)


def _arm_surface_turn(shoulder, elbow, wrist, outside, distance):
    """Turn both links together in the floor plane. Preserve the elbow angle."""
    if distance<=0.:
        return
    fore = (wrist-shoulder)[:2]
    offset = (elbow-shoulder)[:2]
    length = max(np.linalg.norm(fore),np.linalg.norm(offset))
    if length<.01:
        return
    direction = offset if np.linalg.norm(offset)>.01 else fore
    side = direction[0]*outside[1]-direction[1]*outside[0]
    if abs(side)<1.e-6:
        return
    angle = np.sign(side)*min(.3,distance/length)
    c,s = np.cos(angle),np.sin(angle)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


def _arm_samples(scene, rig, side, shot, frames, fade, wrist_offset, direction=None, *, falling=False):
    from .previs_block_motion import align
    from .previs_limb_ground import solve_chain
    from .previs_sole_guard import _local_quaternions

    shape = rig.pose.bones
    names = tuple(side+'_'+joint for joint in ('upper_arm', 'forearm', 'hand'))
    bones = [shape.get(name) for name in names]
    hips = [shape.get(name+'_thigh') for name in (side, 'right' if side == 'left' else 'left')]
    if (not all(bones) or not all(hips)
            or any(not bone.parent or bone.constraints or bone.rotation_mode != 'QUATERNION' for bone in bones)):
        return {}
    first, last = shot['first'], shot['last']
    samples = {name: {} for name in names}
    floor = None
    if (rig.get('octap_previs_shot_id') is not None
            and (falling or 'grounded_body' in rig.get('octap_performance_guard',''))):
        from .previs_finish_ground import _floor
        floor = _floor(scene,rig['octap_previs_shot_id'],{})
    for run in _runs(frames, fade):
        start, end = int(run[0]), int(run[-1])
        weights = _envelope(first, last, start, end, fade)
        for local in np.flatnonzero(weights):
            frame = int(first+local)
            scene.frame_set(frame)
            if rig.hide_render:
                continue
            world = rig.matrix_world
            outside = (np.array(world @ hips[0].head - world @ hips[1].head, copy=True)
                       if direction is None else direction.copy())
            magnitude = np.linalg.norm(outside)
            if magnitude < 1.e-5:
                continue
            outside /= magnitude
            shoulder, elbow, wrist = np.asarray([world @ bone.head for bone in bones])
            weight = weights[local]
            if _arm_on_floor(np.asarray(world @ hips[0].head), shoulder, elbow, wrist, floor):
                turn = _arm_surface_turn(shoulder, elbow, wrist, outside, wrist_offset*weight)
                if turn is None:
                    continue
                trans = (turn,turn)
            else:
                goal = wrist+outside*wrist_offset*weight
                posed = solve_chain(shoulder, elbow, wrist, goal, elbow+outside*.14*weight, -np.inf)
                if posed is None:
                    continue
                new_elbow, new_wrist = posed
                if np.linalg.norm(new_wrist-goal) > .003:
                    continue
                trans = (align(elbow-shoulder, new_elbow-shoulder), align(wrist-elbow, new_wrist-new_elbow))
            for name, bone, quaternion in zip(names, bones, _local_quaternions(rig, bones, trans)):
                samples[name][frame] = (tuple(bone.rotation_quaternion), tuple(quaternion))
    return {name: rows for name, rows in samples.items() if rows}


def _arm_plans(scene, report, poses, fade, wrist_offset, *, grouped=False, walking=False, falling=()):
    moves, operations = {}, []
    for cut, shot in report.items():
        entries = {}
        for row in shot['contacts']:
            if grouped and row['kind'] == 'pair' and row['contact']:
                for name, side in row.get('limbs', ()):
                    axis = np.array([*row['direction'], 0.])
                    if row['objects'][0] == name:
                        axis = -axis
                    entries.setdefault((name, side), []).append((row['frame'], axis))
            elif not grouped and row['kind'] == 'self' and row.get('side'):
                entries.setdefault((row['objects'][0], row['side']), []).append((row['frame'], None))
        for (name, side), evidence in entries.items():
            rig = poses.get(name)
            if not rig or not _editable(rig) or not rig.animation_data.action_slot:
                continue
            frames = [frame for frame, _ in evidence]
            direction = np.median([axis for _, axis in evidence], axis=0) if grouped else None
            if direction is not None and np.linalg.norm(direction) < .5:
                continue
            if walking:
                from .previs_walk_support import clear_arm
                samples = clear_arm(scene, rig, side, shot, frames, fade)
                method = 'walking_arm_clearance'
            else:
                samples = _arm_samples(scene, rig, side, shot, frames, fade, wrist_offset, direction,
                                       falling=name in falling)
                method = 'retreat_penetrating_arm' if grouped else 'avoid_body_surface'
            if not samples:
                continue
            moves.setdefault((cut, rig), {}).update(samples)
            for run in _runs(frames, fade):
                operations.append(dict(shot=cut, objects=[name], side=side, first=int(run[0]),
                                       last=int(run[-1]), method=method,
                                       fallback=bool(wrist_offset)))
    return moves, operations


def _propose(context, cast, data, before, plans, kind):
    from .previs_pose_constraints import _restore, _save_curve_samples
    from .previs_step_guard import AssemblyTrace

    scene = context.scene
    affected, windows = {}, {}
    for (cut, obj), changes in plans.items():
        frames = ({frame+d for rows in changes.values() for frame in rows for d in (-1, 0, 1)}
                  if kind == 'arm' else
                  {int(before[cut]['first']+index+d) for index in np.flatnonzero(np.linalg.norm(changes, axis=1)>1.e-7)
                   for d in (-1, 0, 1)})
        frames = {frame for frame in frames if before[cut]['first'] <= frame <= before[cut]['last']}
        affected.setdefault(cut, set()).update(frames)
        windows[cut, obj.name] = frames
    witnessed = _source_errors(scene, cast, windows, data) if kind == 'arm' else {}
    offsets, arms = [], []
    accepted = False
    try:
        for (cut, obj), changes in plans.items():
            if kind == 'arm':
                arms.append((obj, *_save_curve_samples(obj, changes)))
            else:
                offsets.append(AssemblyTrace._snapshot(obj))
                _position_keys(scene, obj, before[cut]['first'], changes)
        after = scan(context, cast, data, frames_by_shot=affected)
        if not _accept(before, after, affected):
            return before, 'contacts_unchanged_or_new'
        if witnessed and not _projection_passes(witnessed, _source_errors(scene, cast, windows, data),
                                                data['height'], data['fps']):
            return before, 'source_projection_degraded'
        result = _replace_checked(before, after, affected)
        accepted = True
        return result, None
    finally:
        for snapshot in offsets:
            AssemblyTrace._dispose(snapshot, not accepted)
        if not accepted:
            for rig, original, candidate, slot in arms:
                _restore(rig, original, candidate, slot)


def finish(context, cast, data):
    """Separate a whole visible cast, then verify the actual evaluated surfaces."""
    scene = context.scene
    measured = scan(context, cast, data)
    repairs, rejected = [], []
    from .people_contact_groups import construction_intervals
    poses = {rig.name: rig for _, rig, _, _ in cast}
    owned = {rig.name: {frame for first,end in construction_intervals(shot,actor)
                        for frame in range(shot['first']+first+1,shot['first']+end+1)}
             for _,rig,shot,actor in cast}
    from .previs_collision_group import approach_locks
    core = {rig.name: approach_locks(shot,actor,data['fps']) for _,rig,shot,actor in cast}
    # Surface turns must not push a supporting forearm below the floor
    # after the ground pass has settled a measured rolling silhouette.
    falling = {rig.name for _,rig,shot,actor in cast if actor.get('inferred_fall_range')
               and ((shot.get('occlusion_relink') or {}).get('inferred_fall') or {}).get('measured_leg_sweep')}
    saved = scene.frame_current, scene.frame_subframe
    fade = max(1, int(np.ceil(data['fps']*.25)))
    def attempt(before, plans, entries, kind):
        if kind!='set':
            for (cut,obj),values in list(plans.items()):
                protected = owned.get(obj.name,set())
                if kind=='arm':
                    plans[(cut,obj)] = {name: {f:q for f,q in frames.items() if f not in protected}
                                        for name,frames in values.items()}
                    if not any(plans[(cut,obj)].values()):
                        del plans[(cut,obj)]
                elif protected:
                    first = before[cut]['first']
                    for frame in protected:
                        if 0 <= frame-first < len(values):
                            values[frame-first] = 0.
                    if not values.any():
                        del plans[(cut,obj)]
        if not plans:
            return before
        result, reason = _propose(context, cast, data, before, plans, kind)
        if reason is None:
            repairs.extend(entries)
        else:
            rejected.extend(dict(row, rollback=reason) for row in entries)
        return result

    try:
        for cut, scan_result in measured.items():
            local = {cut: scan_result}
            applied = {}
            from . import previs_exchange_clearance
            local, exchange = previs_exchange_clearance.attempt(context, cast, data, cut, local, owned, core)
            if exchange:
                (rejected if exchange.get('rollback') else repairs).append(exchange)
                if not exchange.get('rollback'):
                    local, arm_repairs = previs_exchange_clearance.steady(
                        context,cast,data,cut,local,exchange['objects'])
                    repairs.extend(arm_repairs)
                    from . import previs_exchange_shoulder
                    local, hold = previs_exchange_shoulder.attempt(context, cast, data, cut, local)
                    if hold:
                        (rejected if hold.get('rollback') else repairs).append(hold)
                    if hold and not hold.get('rollback'):
                        source = next((row[2] for row in cast if str(row[2]['id']) == cut), None)
                        if source and source.get('observed_back_hold'):
                            from . import previs_exchange_probe, previs_exchange_install
                            evidence = previs_exchange_probe.decode(
                                source, source['observed_back_hold'],
                                (data['width'], data['height']), data['fps'])
                            local, adjustment = previs_exchange_install.attempt(
                                context, cast, data, cut, local, hold, evidence)
                            if adjustment:
                                (rejected if adjustment.get('rollback') else repairs).append(adjustment)
                            if evidence is not None:
                                from . import previs_exchange_grip
                                local, grip = previs_exchange_grip.attempt(context, cast, data, cut, local)
                                if grip:
                                    (rejected if grip.get('rollback') else repairs).append(grip)
                                if grip and not grip.get('rollback'):
                                    from . import previs_exchange_bridge
                                    local, bridge = previs_exchange_bridge.attempt(
                                        context, cast, data, cut, local, evidence, grip)
                                    if bridge:
                                        (rejected if bridge.get('rollback') else repairs).append(bridge)
                    for name in exchange['objects']:
                        core[name] = set(range(scan_result['first'],scan_result['last']+1))
            from . import previs_stationary_clearance
            local, spectators = previs_stationary_clearance.attempt(
                context, cast, data, cut, local, owned, core)
            if spectators:
                if spectators.get('rollback'):
                    rejected.append(spectators)
                else:
                    repairs.append(spectators)
                    for name in spectators['objects']:
                        core[name] = set(range(scan_result['first'], scan_result['last'] + 1))
            # In a measured handoff the same actor can have several native
            # Actions. Solve by actor first, then protect this depth exchange
            # from any subsequent single-order crowd correction.
            protected = {n:core.get(n,set())|owned.get(n,set()) for n in poses}
            changes, entries = _continuous_dyad(context,cast,data,cut,local[cut],protected)
            linked = False
            if changes:
                proposal = attempt(local, changes, entries, 'cast')
                if proposal is not local:
                    linked = True
                    local = proposal
                    info = next(s for _,_,s,_ in cast if str(s['id'])==cut)
                    arms, items = _crossing_arms(scene,local,poses,fade,protected,linked=info)
                    local = attempt(local,arms,items,'arm')
            changes, entries = ({},[]) if linked else _merged_partner_path(context, cast, data, cut, local[cut], core)
            if changes:
                proposal = attempt(local, changes, entries, 'cast')
                if proposal is not local:
                    local = proposal
                    for (_, rig), path in changes.items():
                        active = np.flatnonzero(np.linalg.norm(path,axis=1)>1.e-7)
                        core[rig.name] = set(core.get(rig.name, ())).union(scan_result['first']+active)
            paths,entries = ({},[]) if linked else _crossing_paths(context,cast,data,cut,local[cut],core)
            routed = linked
            if paths:
                local,reason = _propose(context,cast,data,local,paths,'cast')
                if reason is None:
                    routed = True
                    repairs.extend(entries)
                    arms,arm_entries = _crossing_arms(scene,local,poses,fade,core)
                    local = attempt(local,arms,arm_entries,'arm')
                else:
                    rejected.extend(dict(row,rollback=reason) for row in entries)
            for attempt_number in range(0 if routed else 4):
                plans, entries = _cast_plans(local, poses, core, max(fade,round(data['fps']*.6)), force=attempt_number>=2)
                if not plans:
                    break
                keys = list(dict.fromkeys([*applied,*plans]))
                blank = np.zeros_like(next(iter(plans.values())))
                previous = np.stack([applied.get(k,blank) for k in keys])
                proposed = np.stack([plans.get(k,blank) for k in keys])
                bounded = _bound_cast_changes(keys,entries,previous,proposed,data['fps'])
                changes = {key:delta for key,delta in zip(keys,bounded-previous)
                           if np.max(np.abs(delta))>1.e-5}
                if not changes:break
                applied.update(zip(keys,bounded))
                local = _apply_cast_plans(context, cast, data, local, changes)
                for entry in entries:
                    entry['cumulative_peak_m'] = round(float(np.max(np.linalg.norm(bounded,axis=-1))),5)
                repairs.extend(entries)
            if applied:
                from . import previs_observer_clearance
                local, observer = previs_observer_clearance.attempt(
                    context, cast, data, cut, local, owned, core, applied)
                if observer:
                    (rejected if observer.get('rollback') else repairs).append(observer)
            plans, entries = _set_plans(scene, local, fade)
            local = attempt(local, plans, entries, 'set')
            walkers = {name: rig for name, rig in poses.items() if rig.get('octap_walk_support')}
            if walkers:
                plans, entries = _arm_plans(scene, local, walkers, fade, 0., walking=True)
                local = attempt(local, plans, entries, 'arm')
            from . import previs_seat_clearance
            # A standing contact can mask a local sitting transition. Recheck
            # only if the fixed-wrist solver changed that report. Always try
            # measured seated clearance before moving a wrist away from source.
            checked = seated = None
            for displacement in (0., .04):
                if seated is None and local is not checked:
                    checked = local
                    local, seated = previs_seat_clearance.attempt(context, cast, data, cut, local)
                    if seated:
                        (rejected if seated.get('rollback') else repairs).append(seated)
                plans, entries = _arm_plans(scene, local, poses, fade, displacement, falling=falling)
                local = attempt(local, plans, entries, 'arm')
            plans, entries = _arm_plans(scene, local, poses, fade, .04, grouped=True, falling=falling)
            local = attempt(local, plans, entries, 'arm')
            from . import previs_fall_contact
            plans, entries = previs_fall_contact.plans(scene, cast, data, cut, local[cut])
            wrist_result = attempt(local, plans, entries, 'arm')
            if wrist_result is local and any(row['method'] in ('block_wrist_brace','free_arm_clearance') for row in entries):
                plans, entries = previs_fall_contact.plans(scene, cast, data, cut)
                wrist_result = attempt(local, plans, entries, 'arm')
            local = wrist_result
            if applied:
                from . import previs_crowd_reseat
                local, replacement = previs_crowd_reseat.attempt(
                    context, cast, data, cut, local, owned, core, applied)
                if replacement:
                    (rejected if replacement.get('rollback') else repairs).append(replacement)
            from . import previs_observer_arms
            local, fold = previs_observer_arms.attempt(context, cast, data, cut, local, owned, core)
            if fold:
                (rejected if fold.get('rollback') else repairs).append(fold)
            from . import previs_observer_motion
            local, moving = previs_observer_motion.attempt(context, cast, data, cut, local, owned, core)
            if moving:
                (rejected if moving.get('rollback') else repairs).append(moving)
            if linked:
                local = _verify_hold(context,cast,data,cut,local,repairs,rejected)
            measured[cut] = local[cut]
        return dict(shots=measured, repairs=repairs, rejected=rejected,
                    rolled_back=bool(rejected and not repairs))
    finally:
        scene.frame_set(saved[0], subframe=saved[1])

