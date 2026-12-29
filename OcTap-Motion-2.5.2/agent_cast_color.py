"""Editable colors for generated block casts and their corresponding shots."""
import json
import uuid

import bpy

from .previs_characters import PALETTE
from .previs_retake import SHOT


TRANSACTION = 'octap_agent_cast_color_preview'
HISTORY = 'octap_agent_cast_color_history'
OVERRIDES = 'octap_agent_cast_color_overrides'
PALETTE_NAMES = ('蓝', '红', '绿', '紫', '黄', '粉', '青', '棕', '黄绿', '灰蓝')
_ORIGINAL = 'octap_cast_color_original_material'
_ORIGINAL_SLOT = 'octap_cast_color_original_slot'
_OBJECT_ID = 'octap_cast_color_object_id'


def _read(scene, key):
    return json.loads(scene.get(key, '{}'))


def _isolated(scene, obj):
    return (not obj.library and not obj.override_library and not obj.data.library
            and len(obj.users_scene) == 1 and scene.objects.get(obj.name) == obj)


def generated(rig):
    return bool(rig and rig.type == 'ARMATURE' and rig.get('octap_previs_character_family') == 'BLOCK'
                and 'octap_previs_actor' in rig and SHOT in rig and not rig.get('octap_custom_character'))


def _meshes(rig):
    return [obj for obj in rig.children_recursive if obj.type == 'MESH' and obj.find_armature() == rig
            and obj.material_slots and obj.material_slots[0].material]


def _body(scene, name, *, require_generated=False):
    rig = scene.objects.get(name)
    if not rig or rig.type != 'ARMATURE' or rig.get('octap_previs_character_family') != 'BLOCK':
        raise ValueError('请选择已生成的简化白模人物')
    if (require_generated and not generated(rig)) or rig.get('octap_custom_character') or not _isolated(scene, rig):
        raise ValueError('请选择当前预演内的独立白模人物')
    meshes = _meshes(rig)
    if not meshes:
        raise ValueError('所选角色没有白模材质')
    _require_independent_meshes(scene, meshes)
    return rig, meshes


def _require_independent_meshes(scene, meshes):
    if not meshes:
        return
    datablocks = {obj.data for obj in meshes}
    if any(not _isolated(scene, obj) for obj in meshes):
        raise ValueError('角色网格被其他场景共用，请先建立独立预演')
    owner_scene = next(iter(meshes)).users_scene[0]
    if any(other != owner_scene and any(obj.data in datablocks for obj in other.objects if obj.type == 'MESH')
           for other in bpy.data.scenes):
        raise ValueError('角色网格被其他场景共用，请先建立独立预演')


def _palms(scene,rigs):
    return [obj for obj in scene.objects if obj.type=='MESH' and obj.material_slots
            and obj.material_slots[0].material and obj.get('octap_cast_hand_owner') in rigs]


def _members(scene, rigs, *, require_generated=False):
    members = set()
    materials = set()
    for rig in rigs:
        _, meshes = _body(scene, rig.name, require_generated=require_generated)
        members.update(meshes)
        materials.update((str(rig.get(SHOT)), obj.material_slots[0].material) for obj in meshes)
    for obj in scene.objects:
        if obj.type == 'MESH' and obj.material_slots and obj not in members:
            owner = obj.find_armature()
            if owner and owner not in rigs:
                # A shared material alone cannot distinguish detached parts.
                materials.discard((str(owner.get(SHOT)), obj.material_slots[0].material))
    for obj in scene.objects:
        if (obj.get('octap_screen_parts_owner') and obj.material_slots
                and (str(obj.get(SHOT)), obj.material_slots[0].material) in materials):
            members.add(obj)
    members.update(_palms(scene,rigs))
    _require_independent_meshes(scene, members)
    return members


def _identity(rig):
    value = str(rig.get('octap_previs_identity') or rig.get('octap_display_color_id') or '')
    return value if value.isdecimal() and int(value) > 0 else None


def _scope(rig, only_shot):
    identity = _identity(rig)
    if not generated(rig) or not identity:
        return None
    return (str(rig[SHOT]) if only_shot else '', identity)


def _expand(scene, rigs, only_shot):
    scopes = {_scope(rig, only_shot) for rig in rigs}
    scopes.discard(None)
    return sorted({*rigs, *(obj for obj in scene.objects if generated(obj) and _scope(obj, only_shot) in scopes)},
                  key=lambda rig: rig.name)


def _main_material(rig):
    materials = {obj.material_slots[0].material for obj in _meshes(rig)}
    return next(iter(materials)) if len(materials) == 1 else None


def current_color(rig):
    material = _main_material(rig)
    if material is None:
        return None
    color = material.diffuse_color
    if material.node_tree:
        shader = next((node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED'), None)
        if shader and not shader.inputs['Base Color'].is_linked:
            color = shader.inputs['Base Color'].default_value
    return next((i for i, entry in enumerate(PALETTE, 1)
                 if max(abs(a-b) for a, b in zip(color, entry)) < 1e-5), None)


def _validate(scene, actors, only_shot):
    if (not isinstance(actors, list) or not 1 <= len(actors) <= 64
            or any(not isinstance(name, str) or not name for name in actors)
            or len(set(actors)) != len(actors) or type(only_shot) is not bool or scene.get(TRANSACTION)):
        raise ValueError('请选择不同的简化白模人物，并先处理当前配色预览')


def _slot_state(obj):
    slot = obj.material_slots[0]
    return dict(old=slot.material.name, link=slot.link, fake=slot.material.use_fake_user, color=list(obj.color))


def _restore_slot(obj, row):
    slot = obj.material_slots[0]
    material = bpy.data.materials[row['old']]
    # Preserve the data slot when a piece shares its mesh data with another object.
    if row['link'] == 'DATA' and obj.data.materials[0] == material:
        if slot.link == 'OBJECT':
            slot.material = None
            slot.link = 'DATA'
    else:
        slot.link = 'OBJECT'
        slot.material = material
    if 'color' in row:
        obj.color = row['color']


def _set_slot(obj, material):
    slot = obj.material_slots[0]
    slot.link = 'OBJECT'
    slot.material = material
    obj.color = material.diffuse_color


def _remove_unused(names):
    for name in names:
        material = bpy.data.materials.get(name)
        if material and not material.users:
            bpy.data.materials.remove(material)


def _record_object(scene, row):
    direct = scene.objects.get(row['object'])
    key = row.get('object_id')
    if direct and (not key or direct.get(_OBJECT_ID) == key):
        return direct
    return next((obj for obj in scene.objects if key and obj.get(_OBJECT_ID) == key), None)


def _legacy_originals(scene):
    result = {}
    for record in _read(scene, HISTORY).values():
        for row in record['rows']:
            obj = _record_object(scene, row)
            if obj:
                result.setdefault(obj, row)
    return result


def _remember_original(obj, original):
    if obj.get(_ORIGINAL):
        return False
    material = bpy.data.materials.get(original['old'])
    if material is None:
        return False
    obj[_ORIGINAL] = material
    obj[_ORIGINAL_SLOT] = json.dumps(dict(link=original['link'], color=original.get('color', list(obj.color))))
    return True


def _clear_original(obj):
    for key in (_ORIGINAL, _ORIGINAL_SLOT):
        if key in obj:
            del obj[key]


def _recover(scene, record, *, partial=False):
    rows = [(row, _record_object(scene, row)) for row in record['rows']]
    if not partial:
        for row, obj in rows:
            expected = row.get('material', record.get('material'))
            if (not obj or not bpy.data.materials.get(row['old']) or not obj.material_slots
                    or obj.material_slots[0].material != bpy.data.materials.get(expected)):
                raise ValueError('白模材质已被再次修改，请先恢复后续配色')
            owner = obj.find_armature() if obj.type == 'MESH' else None
            if owner:
                _body(scene, owner.name)
        _require_independent_meshes(scene, [obj for _, obj in rows])
    for row, obj in rows:
        _restore_slot(obj, row)
        if row.get('new_original'):
            _clear_original(obj)
        bpy.data.materials[row['old']].use_fake_user = row['fake']
    _remove_unused({row.get('material', record.get('material')) for row, _ in rows} - {None})


def _changes(scene, groups, only_shot):
    stored = _read(scene, OVERRIDES)
    changes = {}
    for rigs, material in groups:
        for rig in rigs:
            scope = _scope(rig, only_shot)
            if scope is None:
                continue
            shot, identity = scope
            if not only_shot:
                for name, values in stored.items():
                    if name and identity in values:
                        changes[(name, identity)] = None
            changes[scope] = material.name
    return [dict(shot=shot, identity=identity, old=stored.get(shot, {}).get(identity), material=value)
            for (shot, identity), value in changes.items()]


def _persist(scene, changes, *, restore=False):
    if not changes:
        return
    saved = _read(scene, OVERRIDES)
    for row in changes:
        values = saved.setdefault(row['shot'], {})
        value = row['old' if restore else 'material']
        if value is None:
            values.pop(row['identity'], None)
        else:
            values[row['identity']] = value
        if not values:
            del saved[row['shot']]
    scene[OVERRIDES] = json.dumps(saved, ensure_ascii=False)


def _preview(scene, groups, only_shot, *, require_generated=False, notice=None, reference=None):
    materials = {material.name for _, material in groups}
    record = dict(id=uuid.uuid4().hex, rows=[])
    if notice:
        record['notice'] = notice
    try:
        assignments = {}
        rigs = {}
        for chosen, material in groups:
            actors = [rig for rig in _expand(scene, chosen, only_shot) if rig != reference]
            for rig in actors:
                if rig in rigs and rigs[rig] != material:
                    raise ValueError('同一身份不能同时设为两种颜色')
                rigs[rig] = material
            for obj in _members(scene, actors, require_generated=require_generated):
                # An old detached piece associated with two casts is ambiguous.
                if obj in assignments and assignments[obj] != material:
                    raise ValueError('无法判断共用白模分件的配色归属')
                assignments[obj] = material
        original_rows = _legacy_originals(scene)
        original_flags = {obj.material_slots[0].material: obj.material_slots[0].material.use_fake_user
                          for obj in assignments}
        record['overrides'] = _changes(scene, groups, only_shot)
        for obj, material in sorted(assignments.items(), key=lambda item: item[0].name):
            row = _slot_state(obj)
            old = obj.material_slots[0].material
            if not obj.get(_OBJECT_ID):
                obj[_OBJECT_ID] = uuid.uuid4().hex
            row.update(object=obj.name, object_id=obj[_OBJECT_ID], material=material.name, fake=original_flags[old])
            record['rows'].append(row)
            row['new_original'] = _remember_original(obj, original_rows.get(obj, row))
            old.use_fake_user = True
            _set_slot(obj, material)
        scene[TRANSACTION] = json.dumps(record, ensure_ascii=False)
    except Exception:
        _recover(scene, record, partial=True)
        _remove_unused(materials)
        raise
    return dict(preview_id=record['id'], actors=sorted(rig.name for rig in rigs), members=len(assignments))


def _dye_copy(source):
    candidate = source.copy()
    candidate.use_fake_user = False
    return candidate


def _collision(scene, rig, color):
    previous = current_color(rig)
    if not generated(rig) or previous == color or previous is None:
        return None
    identity = _identity(rig)
    others = {_identity(obj) or obj.name: obj for obj in scene.objects
              if generated(obj) and obj != rig and obj[SHOT] == rig[SHOT]
              and (identity is None or _identity(obj) != identity) and current_color(obj) == color}
    if len(others) == 1:
        try:
            return _body(scene, next(iter(others.values())).name, require_generated=True)[0]
        except ValueError:
            pass
    return None


def preview(scene, actors, color, *, swap_on_collision=False, only_shot=False):
    _validate(scene, actors, only_shot)
    if type(color) is not int or not 1 <= color <= len(PALETTE) or type(swap_on_collision) is not bool:
        raise ValueError('请选择有效的身份色')
    rigs = [_body(scene, name)[0] for name in actors]
    other = _collision(scene, rigs[0], color) if swap_on_collision and len(rigs) == 1 else None
    from .compat import solid_material
    groups = [(rigs, solid_material('白模身份色 '+str(color), PALETTE[color-1]))]
    notice = None
    if other:
        groups.append(([other], _dye_copy(_main_material(rigs[0]))))
        notice = '已与人物 '+str(other['octap_previs_actor'])+' 互换'
    result = dict(_preview(scene, groups, only_shot, notice=notice), palette_id=color)
    if other:
        result['swapped_with'] = other.name
    return result


def swap(scene, actor_a, actor_b, *, only_shot=False):
    actors = [actor_a, actor_b]
    _validate(scene, actors, only_shot)
    a, b = [_body(scene, name, require_generated=True)[0] for name in actors]
    first, second = _main_material(a), _main_material(b)
    if first is None or second is None:
        raise ValueError('角色使用多种身体材质，无法确定主色')
    return _preview(scene, [([a], _dye_copy(second)), ([b], _dye_copy(first))], only_shot, require_generated=True)


def match(scene, actors, reference_actor, *, only_shot=False):
    _validate(scene, actors, only_shot)
    if not isinstance(reference_actor, str) or not reference_actor:
        raise ValueError('请选择参考白模人物')
    targets = [_body(scene, name, require_generated=True)[0] for name in actors if name != reference_actor]
    if not targets:
        raise ValueError('请选择参考人物以外的目标白模')
    source = _body(scene, reference_actor, require_generated=True)[0]
    material = _main_material(source)
    if material is None:
        raise ValueError('参考白模的身体使用多种材质，无法确定主色')
    result = _preview(scene, [(targets, _dye_copy(material))], only_shot, require_generated=True, reference=source)
    return dict(result, reference_actor=reference_actor)


def finish(scene, keep, token):
    record = _read(scene, TRANSACTION)
    if not token or record.get('id') != token:
        raise ValueError('身份色候选已变化')
    if keep:
        records = _read(scene, HISTORY)
        records[token] = record
        _persist(scene, record.get('overrides', ()))
        scene[HISTORY] = json.dumps(records, ensure_ascii=False)
    else:
        _recover(scene, record)
    del scene[TRANSACTION]
    return dict(applied=keep)


def restore(scene, token):
    if scene.get(TRANSACTION):
        raise ValueError('请先处理当前配色预览')
    records = _read(scene, HISTORY)
    if token not in records:
        raise ValueError('找不到已采用的身份色')
    record = records.pop(token)
    _recover(scene, record)
    _persist(scene, record.get('overrides', ()), restore=True)
    scene[HISTORY] = json.dumps(records, ensure_ascii=False)
    return dict(restored=True)


def restore_original(scene):
    if scene.get(TRANSACTION):
        raise ValueError('请先处理当前配色预览')
    legacy = _legacy_originals(scene)
    rows = {}
    for obj in scene.objects:
        material = obj.get(_ORIGINAL)
        if material:
            rows[obj] = dict(json.loads(obj[_ORIGINAL_SLOT]), old=material.name)
        elif obj in legacy:
            rows[obj] = legacy[obj]
    _require_independent_meshes(scene, rows)
    for obj, row in rows.items():
        owner = obj.find_armature()
        if owner:
            _body(scene, owner.name)
        if not bpy.data.materials.get(row['old']) or not obj.material_slots:
            raise ValueError('找不到原始配色材质')
    previous = {obj.material_slots[0].material.name for obj in rows}
    flags = {}
    for record in _read(scene, HISTORY).values():
        for row in record['rows']:
            flags.setdefault(row['old'], row['fake'])
            previous.add(row.get('material', record.get('material')))
    for obj, row in rows.items():
        _restore_slot(obj, row)
        _clear_original(obj)
    for name, original in flags.items():
        material = bpy.data.materials.get(name)
        if material and not original and not any(
                obj.type == 'MESH' and obj.material_slots and obj.material_slots[0].material == material
                for other in bpy.data.scenes if other != scene for obj in other.objects):
            material.use_fake_user = False
    for key in (OVERRIDES, HISTORY):
        if key in scene:
            del scene[key]
    _remove_unused(previous - {None})
    return dict(restored=True, members=len(rows))


def apply_saved(scene, rigs):
    """Apply accepted identity colors only to newly generated cast objects."""
    overrides = _read(scene, OVERRIDES)
    if not overrides:
        return
    for rig in rigs:
        scope = _scope(rig, True)
        if scope is None or not _isolated(scene, rig):
            continue
        shot, identity = scope
        name = overrides.get(shot, {}).get(identity, overrides.get('', {}).get(identity))
        material = bpy.data.materials.get(name) if name else None
        if material is None:
            continue
        for obj in _meshes(rig)+_palms(scene,[rig]):
            if _isolated(scene, obj):
                _remember_original(obj, _slot_state(obj))
                _set_slot(obj, material)

