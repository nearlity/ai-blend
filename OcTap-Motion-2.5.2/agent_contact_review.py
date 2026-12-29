"""Read evaluated shoe and tyre contacts on the actual shot's support meshes."""
from collections import defaultdict

from mathutils import Vector

from .render_template import _renderable_objects


def _support(obj):
    return (str(obj.get('octap_set_asset', '')).endswith('/ground')
            or str(obj.get('octap_blockout_id', '')).endswith('-wheel-support')
            or ('octap_blockout_id' in obj and obj.name.split('.')[0] in {'地面', '路面', '车库坡道'}))


def _wheel_groups(mesh, slots):
    tyre_slots = {i for i, slot in enumerate(slots) if slot.material
                  and slot.material.get('octap_vehicle_surface') == '轮胎'}
    edges = defaultdict(set)
    for poly in mesh.polygons:
        if poly.material_index in tyre_slots:
            lead, *rest = poly.vertices
            edges[lead].update(rest)
            for vertex in rest:
                edges[vertex].add(lead)
    remaining = set(edges)
    while remaining:
        first = min(remaining)
        remaining.remove(first)
        group, stack = [first], [first]
        while stack:
            found = edges[stack.pop()] & remaining
            remaining.difference_update(found)
            group.extend(found)
            stack.extend(found)
        yield 'tyre_' + str(first), group


def _leg_groups(mesh):
    # Stock FK and stock Rigify use rigid lower-leg pieces. For a skin use a
    # majority deform weight; missing groups remain explicitly unmeasured.
    by_side = {}
    for group in mesh.vertex_groups:
        name = group.name
        for side, suffix in (('left', 'L'), ('right', 'R')):
            if (name in {side + '_' + part for part in ('foot', 'toe', 'shin')}
                    or any(name == root or name.startswith(root + '.') for root in
                           ('DEF-foot.'+suffix, 'DEF-toe.'+suffix, 'DEF-shin.'+suffix))):
                by_side[group.index] = side
    result = defaultdict(list)
    if by_side:
        for vertex in mesh.data.vertices:
            for weight in vertex.groups:
                if weight.weight > .5 and weight.group in by_side:
                    result[by_side[weight.group]].append(vertex.index)
                    break
    return result.items()


def _gaps(point, grounds):
    measured = []
    for ground, inverse, ray_start in grounds:
        origin = Vector((point.x, point.y, max(ray_start, point.z + 1)))
        hit, local, normal, _ = ground.ray_cast(inverse @ origin, inverse.to_3x3() @ Vector((0, 0, -1)))
        if hit and (inverse.to_3x3().transposed() @ normal).normalized().z > .5:
            measured.append((point.z - (ground.matrix_world @ local).z, ground.name))
    # A footprint under a ramp and a lower floor bears on the upper surface.
    return min(measured) if measured else None


def _solid_palette(obj):
    from .previs_characters import PALETTE
    mat = obj.material_slots[0].material if obj.material_slots else None
    if mat is None:
        return None
    rgba = mat.diffuse_color
    if mat.node_tree:
        shaders = [n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED']
        if len(shaders) != 1 or shaders[0].inputs['Base Color'].is_linked:
            return None
        rgba = shaders[0].inputs['Base Color'].default_value
    rgb = tuple(round(float(v), 4) for v in rgba[:3])
    return next((i for i, value in enumerate(PALETTE, 1) if rgb == value[:3]), None)


def sample(context, shot_id, frames, expected_assets=None):
    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe, scene.camera
    layers = set()
    for layer in scene.view_layers:
        if layer.use:
            layers.update(_renderable_objects(layer.layer_collection))
    meshes = [obj for obj in scene.objects if obj.type == 'MESH' and obj in layers]
    supports = [obj for obj in meshes if _support(obj)]
    expected_assets = expected_assets or {}
    fixtures = defaultdict(list)
    for obj in meshes:
        key = obj.get('octap_set_asset')
        if key in expected_assets:
            fixtures[key].append(obj)
    # Static set parts and animated tracked vehicles are published by different
    # paths; both retain the stock tyre surface on their actual wheel faces.
    vehicles = [obj for obj in meshes if any(slot.material and slot.material.get('octap_vehicle_surface') == '轮胎'
                                            for slot in obj.material_slots)]
    bodies, cast = {}, defaultdict(list)
    for obj in meshes:
        owner = obj.find_armature()
        if owner and 'octap_previs_actor' in owner:
            if str(owner.get('octap_previs_shot_id', '')) == str(shot_id):
                bodies[obj] = owner
            if owner.get('octap_previs_character_family') == 'BLOCK' and not owner.get('octap_custom_character'):
                identity = str(owner.get('octap_previs_identity', ''))
                if identity and identity != '0' and not identity.startswith('unknown:'):
                    cast[identity].append((obj, owner))
    samples, findings, colors, overlaps = [], [], [], []
    sampled_colors = defaultdict(set)
    scale_mm = 1000 * scene.unit_settings.scale_length
    try:
        for frame in dict.fromkeys(frames):
            if (scene.frame_current, scene.frame_subframe) != (frame, 0):
                scene.frame_set(frame)
            graph = context.evaluated_depsgraph_get()
            for asset, exposures in expected_assets.items():
                if frame in exposures and not any(not o.hide_render and o.visible_get() for o in fixtures[asset]):
                    findings.append(dict(check='set_continuity', frame=frame, asset=asset,
                                         reason='no_renderable_registered_match_at_source_exposure'))
            from .agent_restore_animation import _contacts
            for actor in sorted(set(bodies.values()), key=lambda o: o.name):
                if actor.hide_render or not actor.visible_get():
                    continue
                try:
                    hits = _contacts(context, actor)
                except ValueError as exc:
                    overlaps.append(dict(frame=frame, actor=actor.name, state='unmeasured', reason=str(exc)))
                    continue
                pairs = sorted({(a, b) for a, _, b, _ in hits})
                row = dict(frame=frame, actor=actor.name, triangle_pairs=len(hits), object_pairs=pairs[:8])
                overlaps.append(row)
                if hits:
                    findings.append(dict(check='intersections', **row))
            for identity, members in cast.items():
                local = [(obj, owner) for obj, owner in members if obj in bodies and not obj.hide_render
                         and not owner.hide_render and obj.visible_get()]
                if not local:
                    continue
                values = {color for obj, _ in local if (color := _solid_palette(obj.evaluated_get(graph)))}
                if not values:
                    continue
                sampled_colors[identity].update(values)
                # A static palette on another registered shot is a useful reference.
                # Animated materials there must instead be sampled at their own exposure.
                peers = set()
                for obj, owner in members:
                    if obj in bodies or not obj.material_slots:
                        continue
                    mat = obj.material_slots[0].material
                    if mat is not None and not (mat.animation_data or (mat.node_tree and mat.node_tree.animation_data)):
                        peer = _solid_palette(obj)
                        if peer is not None:
                            peers.add(peer)
                row = dict(frame=frame, identity=identity, palette_ids=sorted(values),
                           other_shot_static_palette_ids=sorted(peers))
                colors.append(row)
                if len(sampled_colors[identity] | peers) > 1:
                    findings.append(dict(check='identity_color', **row))
            grounds = []
            for obj in supports:
                if obj.hide_render or not obj.visible_get():
                    continue
                ground = obj.evaluated_get(graph)
                if abs(ground.matrix_world.to_3x3().determinant()) < 1e-10:
                    continue
                top = max((ground.matrix_world @ Vector(corner)).z for corner in ground.bound_box)
                grounds.append((ground, ground.matrix_world.inverted(), top+1))
            feet = {}
            for obj in [*bodies, *vehicles]:
                if obj.hide_render or not obj.visible_get():
                    continue
                mesh = obj.evaluated_get(graph)
                actor = bodies.get(obj)
                if actor and actor.hide_render:
                    continue
                groups = _leg_groups(mesh) if actor else _wheel_groups(mesh.data, mesh.material_slots)
                for part, indices in groups:
                    point = min((mesh.matrix_world @ mesh.data.vertices[i].co for i in indices), key=lambda p:p.z)
                    key = (actor.name if actor else obj.name, part)
                    if key not in feet or feet[key].z > point.z:
                        feet[key] = point
            for (owner, part), point in feet.items():
                gap = _gaps(point, grounds)
                row = dict(frame=frame, object=owner, part=part, support=gap[1] if gap else None,
                           gap_mm=round(scale_mm*gap[0], 3) if gap else None,
                           lowest_world_xy_mm=[round(scale_mm*value, 3) for value in (point.x, point.y)])
                samples.append(row)
                if gap and scale_mm*gap[0] < -3:
                    findings.append(dict(check='ground_contact', **row))
    finally:
        if (scene.frame_current, scene.frame_subframe) != saved[:2]:
            scene.frame_set(saved[0], subframe=saved[1])
        if scene.camera != saved[2]:
            scene.camera = saved[2]
    return dict(samples=samples, identity_colors=colors, triangle_overlaps=overlaps, findings=findings, threshold_mm=-3,
                basis='evaluated_lower_skin_or_tyre_to_registered_ground',
                measured_contacts=sum(row['gap_mm'] is not None for row in samples))
