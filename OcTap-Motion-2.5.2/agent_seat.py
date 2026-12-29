"""Edit a measured, fixed previs seat through the blockout preview tools."""
import json
import math
import uuid

import bpy
from mathutils import Matrix, Vector

from .blockout_spec import vector

PENDING = 'octap_agent_seat_preview'
_BACKUP = 'octap_agent_seat_backup_mesh'
_PRIOR = 'octap_agent_seat_prior'
_PRIOR_MESH = 'octap_agent_seat_prior_mesh'
_GENERATED = 'octap_agent_seat_edit_mesh'
_SHAPE = ('width', 'height', 'reach', 'thickness', 'recline', 'base')
_FLOOR = 'octap_previs_seat_floor_z'


def _shape(obj):
    return {key: float(obj['octap_seat_' + key]) for key in _SHAPE}


def _placement(obj):
    # A shot-hidden object can have an unevaluated identity matrix_world after
    # reopening a blend. Installed fixed seats have no parent or constraints.
    return obj.matrix_basis.copy() if obj.parent is None and not obj.constraints else obj.matrix_world.copy()


def seats(scene):
    owners = _active_owners(scene)
    return [obj for obj in scene.objects if obj.type == 'MESH'
            and obj.get('octap_previs_stationary_seat') and obj.get('octap_previs_seat_id')
            and ('octap_blockout_owner' not in obj or obj['octap_blockout_owner'] in owners)
            and len(obj.data.vertices) and all('octap_seat_' + key in obj for key in _SHAPE)]


def _active_owners(scene):
    return {col['octap_blockout_owner'] for col in scene.collection.children
            if 'octap_blockout_owner' in col and not col.hide_render}


def _ground_at(scene, shot, xy, spec):
    from mathutils.geometry import intersect_ray_tri
    support_names = {'地面', '台阶', '踏步', '平台', '站台', '地板'}
    supports = {row['id'] for row in spec.get('objects', []) if str(row.get('shot_id')) == shot
                and row.get('name') in support_names}
    if not supports:
        return None
    owners = _active_owners(scene)
    down = Vector((0, 0, -1))
    heights = []
    for obj in scene.objects:
        if obj.get('octap_blockout_id') not in supports or obj.get('octap_blockout_owner') not in owners or obj.type != 'MESH':
            continue
        world = _placement(obj)
        pts = [world @ v.co for v in obj.data.vertices]
        ray = Vector((*xy, max(v.z for v in pts) + 1.))
        obj.data.calc_loop_triangles()
        for tri in obj.data.loop_triangles:
            a, b, c = (pts[index] for index in tri.vertices)
            normal = (b-a).cross(c-a)
            if normal.z <= 0 or normal.xy.length > .65*normal.z:
                continue
            hit = intersect_ray_tri(a, b, c, down, ray, True)
            if hit is not None:
                heights.append(hit.z)
    return max(heights, default=None)


def _source_row(obj, spec):
    ident = obj.get('octap_blockout_id')
    return next((row for row in spec.get('objects', [])
                 if row['id'] == ident and 'seat_model' in row), None)


def _store_row(scene, obj, prior):
    from .blockout_seat import hull_geometry
    spec = json.loads(scene.get('octap_blockout_spec', '{}'))
    row = _source_row(obj, spec)
    if row is None:
        return
    if prior is not None:
        row.clear()
        row.update(prior)
    else:
        state = describe(obj)
        shape = _shape(obj)
        vertices, faces = hull_geometry(shape, state['facing_xy'])
        row.update(vertices=vertices, faces=faces, seat_model=shape, seat_origin=state['location'],
                   location=state['location'], rotation=[0., 0., 0.], seat_facing=state['facing_xy'],
                   seat_floor_z=state['floor_z'])
    scene['octap_blockout_spec'] = json.dumps(spec, ensure_ascii=False)


def _physical_bounds(obj, world):
    forward = (world.to_3x3() @ Vector((0, 1, 0))).xy.normalized()
    right = Vector((forward.y, -forward.x))
    points = [world @ v.co for v in obj.data.vertices]
    if not points:
        raise ValueError('座椅没有可测量的几何')
    across = [v.xy.dot(right) for v in points]
    along = [v.xy.dot(forward) for v in points]
    bottom, top = min(v.z for v in points), max(v.z for v in points)
    return dict(width=max(across)-min(across), depth=max(along)-min(along), height=top-bottom,
                bottom_z=bottom, seat_z=world.translation.z)


def describe(obj):
    world = _placement(obj)
    forward = world.to_3x3() @ Vector((0, 1, 0))
    facing = forward.xy.normalized()
    actual = _physical_bounds(obj, world)
    floor = obj.get(_FLOOR)
    params = _shape(obj)
    params['recline_degrees'] = math.degrees(params.pop('recline'))
    return dict(object_id=obj['octap_previs_seat_id'], name=obj.name,
                shot_id=str(obj.get('octap_previs_shot_id', '')),
                occupant_id=str(obj.get('octap_previs_seat_actor') or ''),
                evidence=str(obj.get('octap_previs_seat_evidence') or ''),
                location=list(world.translation), facing_xy=list(facing), actual=actual, floor_z=floor,
                grounded=abs(actual['bottom_z']-floor) < .002 if floor is not None else None,
                can_restore=bool(obj.get(_PRIOR)), **params)


def _snapshot(obj):
    return dict(matrix=[list(row) for row in obj.matrix_basis], shape=_shape(obj), floor=obj.get(_FLOOR))


def _restore(obj, state, mesh):
    obj.data = mesh
    obj.matrix_basis = Matrix(state['matrix'])
    for key, value in state['shape'].items():
        obj['octap_seat_' + key] = value
    if state.get('floor') is not None:
        obj[_FLOOR] = state['floor']
    elif _FLOOR in obj:
        del obj[_FLOOR]


def _release(mesh):
    if mesh and mesh.users == 0 and mesh.get(_GENERATED):
        bpy.data.meshes.remove(mesh)


def preview(context, obj, args):
    from .blockout_seat import build_seat_mesh
    scene = context.scene
    if scene.get(PENDING) or scene.get('octap_blockout_transaction'):
        raise ValueError('请先应用或取消白模预览')
    if obj.library or len(obj.users_scene) != 1 or obj.mode != 'OBJECT':
        raise ValueError('请在独立预演的物体模式中调整座椅')
    if 'size' in args or 'rotation' in args:
        raise ValueError('请使用座椅的尺寸和 facing_xy 设置朝向')
    values = args.get('seat', {})
    allowed = {'width', 'reach', 'height', 'thickness', 'base', 'recline_degrees', 'facing_xy', 'floor_z', 'restore_previous'}
    if not isinstance(values, dict) or set(values) - allowed:
        raise ValueError('座椅参数无效')
    restoring = values.get('restore_previous')
    if 'restore_previous' in values and (restoring is not True or len(values) != 1 or 'location' in args):
        raise ValueError('恢复座椅时请仅指定 restore_previous=true')
    if not values and 'location' not in args:
        raise ValueError('请提供要调整的座椅参数')
    before = _snapshot(obj)
    spec = json.loads(scene.get('octap_blockout_spec', '{}'))
    source = _source_row(obj, spec)
    if source is not None:
        before['row'] = source
    old = obj.data
    new_mesh = None
    if restoring:
        history = json.loads(obj.get(_PRIOR, '[]'))
        prior_mesh = obj.get(_PRIOR_MESH + str(len(history)))
        if not history or not prior_mesh:
            raise ValueError('这把座椅没有上次调整记录')
        target = history[-1]
    else:
        shape = before['shape'].copy()
        floor = vector([values['floor_z']], 1, '座椅地面高度')[0] if 'floor_z' in values else before['floor']
        for key in values.keys() - {'facing_xy', 'floor_z', 'restore_previous'}:
            val = vector([values[key]], 1, '座椅参数')[0]
            if key == 'recline_degrees':
                if not -60 <= val <= 60:
                    raise ValueError('靠背倾角应在 -60 到 60 度之间')
                shape['recline'] = math.radians(val)
            elif val < 0 or (key != 'base' and val <= .001):
                raise ValueError('座椅尺寸必须为正，支座高度可为零')
            else:
                shape[key] = val
        world = _placement(obj)
        if 'facing_xy' in values:
            facing = Vector(vector(values['facing_xy'], 2, '座椅朝向'))
            existing = (world.to_3x3() @ Vector((0, 1, 0))).xy
            if min(facing.length, existing.length) < 1e-6:
                raise ValueError('座椅朝向需要非零的水平向量')
            yaw = math.atan2(facing.y, facing.x) - math.atan2(existing.y, existing.x)
            turn = Matrix.Rotation(yaw, 4, 'Z') @ world
            turn.translation = world.translation
            world = turn
        if 'location' in args:
            world.translation = vector(args['location'], 3, '座椅接缝世界位置')
            if 'floor_z' not in values:
                support = _ground_at(scene, str(obj.get('octap_previs_shot_id','')), world.translation.xy, spec)
                if support is not None:
                    floor = support

    token = uuid.uuid4().hex
    try:
        scene[_BACKUP] = old
        scene[PENDING] = json.dumps(dict(id=token, object=obj.name, before=before, restoring=bool(restoring)))
        if restoring:
            _restore(obj, target, prior_mesh)
        else:
            if shape != before['shape']:
                new_mesh = bpy.data.meshes.new(obj.name + ' · 座椅调整')
                new_mesh[_GENERATED] = True
                for mat in old.materials:
                    new_mesh.materials.append(mat)
                build_seat_mesh(new_mesh, **shape)
                obj.data = new_mesh
                for key, value in shape.items():
                    obj['octap_seat_' + key] = value
            ground_shift = 0.
            if floor is not None:
                ground_shift = floor - _physical_bounds(obj, world)['bottom_z']
                if abs(ground_shift) > 1e-6:
                    world.translation.z += ground_shift
                obj[_FLOOR] = floor
            if 'location' in args or 'facing_xy' in values or abs(ground_shift) > 1e-6:
                if obj.parent is None and not obj.constraints:
                    obj.matrix_basis = world
                else:
                    obj.matrix_world = world
        context.view_layer.update()
        return dict(preview_id=token, kind='blockout', seat=describe(obj))
    except Exception:
        _restore(obj, before, old)
        for key in (PENDING, _BACKUP):
            if key in scene:
                del scene[key]
        _release(new_mesh)
        raise


def finish(scene, keep, token):
    state = json.loads(scene[PENDING])
    if not token or token != state['id']:
        raise ValueError('座椅预览已变化')
    obj = scene.objects.get(state['object'])
    if obj is None:
        raise ValueError('请先恢复正在调整的座椅物体')
    unused = None
    if keep:
        history = json.loads(obj.get(_PRIOR, '[]'))
        if 'row' in state['before']:
            _store_row(scene, obj, history[-1].get('row') if state['restoring'] else None)
        if state['restoring']:
            unused = scene[_BACKUP]
            del obj[_PRIOR_MESH + str(len(history))]
            history.pop()
        else:
            history.append(state['before'])
            obj[_PRIOR_MESH + str(len(history))] = scene[_BACKUP]
        if history:
            obj[_PRIOR] = json.dumps(history)
        elif _PRIOR in obj:
            del obj[_PRIOR]
    else:
        unused = obj.data
        _restore(obj, state['before'], scene[_BACKUP])
    del scene[_BACKUP]
    del scene[PENDING]
    _release(unused)
    return dict(applied=keep)
