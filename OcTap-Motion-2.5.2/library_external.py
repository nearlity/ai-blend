"""Read-only access to named Blender action assets, without an OcTap index."""
import json
import os
from pathlib import Path

PREFIX = 'blend-action:'
_managed = ''


def _key(value):
    return os.path.normcase(os.path.normpath(value)) if value else ''


def same_path(left, right):
    return bool(left and right and _key(left) == _key(right))


def set_managed(path):
    global _managed
    _managed = _key(path)


def is_managed(path):
    return bool(_managed and _key(path) == _managed)


def libraries(context):
    """Read live local preferences. No file queries in asset shelf draw."""
    settings = getattr(getattr(context, 'preferences', None), 'filepaths', None)
    items = getattr(settings, 'asset_libraries', ())
    for entry in items.values() if isinstance(items, dict) else items:
        if (not getattr(entry, 'enabled', True) or getattr(entry, 'use_remote_url', False)
                or not getattr(entry, 'name', '') or not getattr(entry, 'path', '')):
            continue
        if os.path.isabs(entry.path):
            yield entry


def source(context, name, path):
    for entry in libraries(context):
        if entry.name == name and same_path(entry.path, path):
            return entry
    raise ValueError('资产库已移除或路径已变化，请重新选择')


def _within(file_key, folder_key):
    return bool(folder_key and file_key.startswith(folder_key.rstrip(os.sep) + os.sep))


def owner(context, file):
    """Prefer a nested library over its parent. Ignore managed payloads."""
    key = _key(file)
    if not key.lower().endswith('.blend') or _within(key, _managed):
        return None
    best = None
    for entry in libraries(context):
        path = _key(entry.path)
        if _within(key, path) and (best is None or len(path) > len(_key(best.path))):
            best = entry
    return best


def _record(entry, relative, title):
    path = Path(relative.replace('\\', '/'))
    if (not title or path.anchor or ':' in relative or path.suffix.lower() != '.blend'
            or any(piece.casefold() in {'..', '.octap', '_trash'} for piece in path.parts)):
        raise ValueError('无效的 Blender 动作资产路径')
    identity = PREFIX + json.dumps([entry.name, entry.path, path.as_posix(), title], ensure_ascii=False)
    return dict(id=identity, title=title, library=entry.name, directory=entry.path,
                cache_path=str(Path(entry.path) / path), asset_kind='blender_action')


def from_asset(context, asset):
    if getattr(asset, 'id_type', None) != 'ACTION' or getattr(asset, 'local_id', None) is not None:
        return None
    file = getattr(asset, 'full_library_path', '')
    entry = owner(context, file)
    if entry:
        return _record(entry, str(Path(file).relative_to(entry.path)), asset.name)
    return None


def from_weak_reference(entry, relative):
    separator = '.blend/Action/'
    index = relative.lower().find(separator.lower())
    if index < 0:
        raise ValueError('请选择 Blender 动作资产')
    return _record(entry, relative[:index+6], relative[index+len(separator):])


def resolve(context, identity):
    try:
        values = json.loads(identity[len(PREFIX):])
        if not isinstance(values, list) or not all(isinstance(x, str) for x in values):
            raise ValueError
        name, directory, relative, title = values
    except (ValueError, TypeError):
        raise ValueError('无效的 Blender 动作标识') from None
    return _record(source(context, name, directory), relative, title)


def _check_motion(target, action):
    """Only ordinary pose transforms can be restored by the preview transaction."""
    from . import compat, characters
    if len(action.slots) != 1 or action.slots[0].target_id_type != 'OBJECT':
        raise ValueError('请选择单个骨架动作槽的动作')
    # Blender will leave the object unbound if the original slot used another rig's name.
    action.slots[0].name_display = target.name
    paths = {bone.path_from_id(): bone for bone in target.pose.bones}
    rotations = {'rotation_quaternion': 'QUATERNION', 'rotation_axis_angle': 'AXIS_ANGLE',
                 'rotation_euler': 'XYZ'}
    modes = {}
    keyed = False
    skipped = 0
    for curve in compat.action_curves(action, action.slots[0]):
        if curve.mute:
            continue
        path, _, channel = curve.data_path.rpartition('.')
        if not path.startswith('pose.bones[') or channel not in {*rotations, 'location', 'scale'}:
            curve.mute = True  # Leave object placement, drivers and custom properties alone.
            skipped += 1
            continue
        bone = paths.get(path)
        if bone is None:
            raise ValueError('骨骼名称不匹配，请导入来源骨架后重定向')
        if channel in rotations:
            mode = rotations[channel]
            if mode == 'XYZ' and bone.rotation_mode not in {'QUATERNION', 'AXIS_ANGLE'}:
                mode = bone.rotation_mode
            if modes.setdefault(bone.name, mode) != mode:
                raise ValueError('同一根骨骼混用多种旋转通道，请先整理源动作')
        keyed |= bool(curve.keyframe_points or curve.sampled_points)
    if not keyed:
        raise ValueError('动作没有可用的骨骼变换关键帧')
    for prop in list(action.keys()):
        if prop.startswith('octap_'):
            del action[prop]
    action['octap_rotation_modes'] = json.dumps(modes)
    action['octap_target_fingerprint'] = characters.rest_fingerprint(target)
    return skipped


def _append(context, identity, target):
    import bpy
    record = resolve(context, identity)
    path = Path(record['cache_path']).resolve()
    if (not path.is_relative_to(Path(record['directory']).resolve()) or not path.is_file()
            or _within(_key(path), _managed) or any(p.casefold() in {'_trash', '.octap'} for p in path.parts)):
        raise ValueError('动作文件已移动或不属于此库，请刷新')
    if bpy.data.filepath and path == Path(bpy.data.filepath).resolve():
        raise ValueError('请在其他工程中使用此动作库')
    with bpy.data.libraries.load(str(path), link=False, assets_only=True) as (available, load):
        if record['title'] not in available.actions:
            raise ValueError('找不到此动作资产，请刷新')
        load.actions = [record['title']]
    action = load.actions[0]
    if not action or action.library:
        raise ValueError('无法追加此动作，请检查源文件')
    try:
        if action.asset_data is None:
            raise ValueError('请选择已标记为资产的动作')
        action.asset_clear()
        action.use_fake_user = False
        skipped = _check_motion(target, action)
        return action, skipped
    except Exception:
        bpy.data.actions.remove(action)
        raise


def use(context, record, *, apply=False, replace_stale=False):
    import bpy
    from . import character_actions, motion, operators, target_sync, ui_state
    from .licensing import require_authorized
    require_authorized()
    character_actions.ensure_replace_allowed(context, replace_stale)
    target = target_sync.resolve_target(context)
    if target is None:
        from . import my_characters
        if my_characters.pending(context.scene.octap_motion_shots):
            target=my_characters.load(context)
    target=target_sync.require_target(context,target)
    if target.get('octap_viewing_source') or not target.is_editable:
        raise ValueError('请选择可编辑的目标骨架')
    scene = context.scene
    settings = scene.octap_motion
    action, skipped = _append(context, record['id'], target)
    try:
        if settings.target != target:
            settings.target = target
        if motion.preview_active(context):
            operators.restore_preview_reference(context)
        motion.begin_preview(context, target, action)
        if target.animation_data.action_slot != action.slots[0]:
            target.animation_data.action_slot = action.slots[0]
            scene.frame_set(scene.frame_start)
    except Exception:
        if not action.users:
            bpy.data.actions.remove(action)
        raise
    operators._bump_preview_revision(context)
    operators._reference_from_asset(context, {})
    ui_state.clear_preview(context)  # Native playback has no retarget parameters.
    settings.preview_active = True
    settings.action_name = action.name
    if apply:
        character_actions.commit_preview(context, action.name)
    else:
        ui_state.set_status(context, '预览 · ' + action.name)
    if skipped:
        ui_state.set_status(context, ('已应用' if apply else '预览') + ' · 仅使用骨骼变换')
    return action
