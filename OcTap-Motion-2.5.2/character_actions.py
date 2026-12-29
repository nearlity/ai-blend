"""Persistent character Action assignments and explicit application transactions.

Retargeting stays in the existing Motion v1 adapter. This module only coordinates
ownership, current Action selection and optional NLA placement.
"""
import json
import math
import uuid
from datetime import datetime, timezone

ACTION_ID = 'octap_character_action_id'
ASSIGNED = 'octap_assigned_actions'
REMOVED = 'octap_removed_actions'
PREVIOUS = 'octap_library_before_apply'
REST = 'octap_library_rest'


class StalePreviewError(ValueError):
    pass


def _backup(state, expected=None):
    from .motion import pack_animation
    serial = pack_animation(state)
    # Library actions change the active slot and NLA evaluation, never the
    # tracks themselves. Keep any intervening edits to strips, mute and solo.
    serial['tracks'] = []
    backup = {'state':json.dumps(serial)}
    if state['action'] is not None:
        backup['original'] = state['action']
    if expected is not None:
        backup['expected'] = expected
    return backup


def _restore(context, target, backup):
    from . import motion
    state = motion.unpack_animation(target,json.loads(backup['state']),backup.get('original'))
    motion.restore_animation(target,state)
    context.scene.frame_set(context.scene.frame_current,subframe=context.scene.frame_subframe)


def has_previous(target):
    saved = target.get(PREVIOUS)
    current = target.animation_data.action if target.animation_data else None
    return bool(saved and current and saved.get('expected') == current)


def enter_rest(context,target):
    from mathutils import Matrix
    from . import motion
    if REST in target:
        return
    data = target.animation_data
    if not target.is_editable:
        raise ValueError('请选择可编辑的本地角色')
    if data and data.use_tweak_mode:
        raise ValueError('请先退出 NLA 条带编辑')
    if target.mode == 'EDIT':
        raise ValueError('请先退出骨架编辑')
    backup = _backup(motion.capture_animation(target))
    # The armature datablock can be shared by several actors. Neutralise only
    # this object's pose channels, constraints and pose-transform drivers.
    constraints = [(bone.name,c.name) for bone in target.pose.bones for c in bone.constraints if not c.mute]
    drivers = [(d.data_path,d.array_index) for d in data.drivers
               if d.data_path.startswith('pose.bones[') and not d.mute] if data else []
    backup['paused'] = json.dumps([constraints,drivers])
    target[REST] = backup
    try:
        if data:
            data.use_nla=False
            data.action=None
        _pause_pose_channels(target,constraints,drivers,True)
        for bone in target.pose.bones:
            bone.matrix_basis=Matrix.Identity(4)
        context.view_layer.update()
    except Exception:
        _pause_pose_channels(target,constraints,drivers,False)
        _restore(context,target,target[REST])
        del target[REST]
        raise


def _pause_pose_channels(target,constraints,drivers,mute):
    for bone_name,name in constraints:
        bone=target.pose.bones.get(bone_name)
        constraint=bone.constraints.get(name) if bone else None
        if constraint:constraint.mute=mute
    if target.animation_data:
        for path,index in drivers:
            curve=target.animation_data.drivers.find(path,index=index)
            if curve:curve.mute=mute


def resume_if_rest(context,target):
    saved=target.get(REST)
    if not saved:
        return False
    constraints,drivers=json.loads(saved['paused'])
    data=target.animation_data
    if data and data.action:
        # An Action assigned through Blender while paused takes precedence.
        # Detaching the backup must not orphan the Action that was put aside.
        original=saved.get('original')
        if original:original.use_fake_user=True
        data.use_nla=json.loads(saved['state'])['use_nla']
    else:
        _restore(context,target,saved)
    _pause_pose_channels(target,constraints,drivers,False)
    context.view_layer.update()
    del target[REST]
    return True


def restore_previous(context,target):
    if not has_previous(target):
        raise ValueError('当前角色没有这次应用前的记录')
    _restore(context,target,target[PREVIOUS])
    del target[PREVIOUS]


def _ids(owner, key):
    try:
        value = json.loads(owner.get(key, '[]'))
        return list(dict.fromkeys(str(item) for item in value if isinstance(item, str))) if isinstance(value, list) else []
    except (TypeError, ValueError):
        return []


def _write_ids(owner, key, values):
    owner[key] = json.dumps(list(dict.fromkeys(values)))


def _identifier(action):
    return str(action.get(ACTION_ID) or 'name:' + action.name)


def _fingerprint(target):
    from .characters import rest_fingerprint
    return rest_fingerprint(target)


def applied_actions(target, actions=None):
    """Read-only list, including matching Actions made before this registry."""
    if target is None or target.type != 'ARMATURE':
        return []
    if actions is None:
        import bpy
        actions = bpy.data.actions
    expected = _fingerprint(target)
    assigned, removed = set(_ids(target, ASSIGNED)), set(_ids(target, REMOVED))
    result = []
    for action in actions:
        identifier = _identifier(action)
        produced = action.get('octap_applied') or action.get('octap_motion_schema') or identifier in assigned
        if produced and action.get('octap_target_fingerprint') == expected and identifier not in removed:
            result.append(action)
    return sorted(result, key=lambda action: action.name.casefold())


def record_applied(target, action):
    expected = _fingerprint(target)
    if action.get('octap_target_fingerprint') != expected:
        raise ValueError('动作与当前角色骨架不一致，请重新适配')
    identifier = action.get(ACTION_ID) or uuid.uuid4().hex
    action[ACTION_ID] = identifier
    action['octap_applied'] = True
    action.use_fake_user = True
    _write_ids(target, ASSIGNED, _ids(target, ASSIGNED) + [identifier])
    _write_ids(target, REMOVED, [item for item in _ids(target, REMOVED)
                               if item not in {identifier, 'name:' + action.name}])
    asset_id = action.get('octap_asset_id')
    if isinstance(asset_id, str) and len(asset_id) == 64:
        # Usage belongs to the local profile, never the formal asset index.
        # A read-only profile must not undo an otherwise valid application.
        from .storage import atomic_json, data_root, read_json
        try:
            path = data_root() / 'recent-assets.json'
            recent = read_json(path, {})
            items = recent.get('assets', {}) if isinstance(recent, dict) else {}
            items = dict(items) if isinstance(items, dict) else {}
            items[asset_id] = datetime.now(timezone.utc).isoformat()
            atomic_json(path, {'version': 1, 'assets': items})
        except OSError:
            pass
    return action


def ensure_replace_allowed(context, replace_stale=False):
    from . import ui_state
    settings = context.scene.octap_motion
    if settings.busy:
        raise ValueError('任务处理中，请稍后重试')
    if settings.bake_ready:
        raise ValueError('请先导入烘焙结果')
    if ui_state.preview_stale(context) and not replace_stale:
        raise StalePreviewError('预览参数已变化；请确认使用当前参数覆盖预览')


def _finish_preview(context):
    from . import ui_state
    from .operators import _bump_preview_revision
    settings = context.scene.octap_motion
    settings.preview_active = False
    settings.preview_reference_json = ''
    ui_state.clear_preview(context)
    _bump_preview_revision(context)


def commit_preview(context, name='', replace_stale=False):
    """The existing APPLY identifier commits its current preview in one step."""
    from .licensing import require_authorized
    require_authorized()
    from . import motion, ui_state
    ensure_replace_allowed(context, replace_stale)
    if ui_state.preview_stale(context):
        ui_state.refresh_preview(context)
        if context.scene.octap_motion.busy:
            raise ValueError('正在更新长动作，请完成后应用')
    state = motion._preview_state(context)
    if state is None:
        raise ValueError('没有待应用的预览动作')
    target = state['target']
    action = motion.apply_preview(context, name or context.scene.octap_motion.action_name)
    recipe = ui_state._recipe(context)
    if recipe.get('asset_id'):
        action['octap_asset_id'] = recipe['asset_id']
    record_applied(target, action)
    target[PREVIOUS] = _backup(state['animation'], action)
    _finish_preview(context)
    ui_state.set_status(context, '已应用到 ' + target.name + '：' + action.name)
    return action


def selected_targets(context):
    """Only explicitly selected armatures; mesh selections do not broaden scope."""
    return list(dict.fromkeys(obj for obj in context.selected_objects if obj.type == 'ARMATURE'))


def _targets(context, targets):
    if targets is not None:
        return list(dict.fromkeys(targets))
    from .operators import _target
    return [_target(context)]


def _apply_data(context, record, metadata, arrays, targets=None, replace_stale=False):
    from .licensing import require_authorized
    require_authorized()
    from . import characters, motion, ui_state, target_sync
    from .motion_asset_blender import apply_asset as adapt
    from .operators import retarget_settings, restore_preview_reference
    ensure_replace_allowed(context, replace_stale)
    targets = _targets(context, targets)
    if not targets:
        raise ValueError('请先选中角色骨架')
    settings = context.scene.octap_motion
    original_target = settings.target
    common = retarget_settings(context)
    result = {'applied': [], 'skipped': []}
    title = record.get('title') or '生成动作'
    for target in targets:
        try:
            if target is None or target.type != 'ARMATURE':
                raise ValueError('不是角色骨架')
            target_sync.require_target(context, target)
            mapping = (common.get('target_mapping') if target == original_target
                       else characters.auto_mapping(target))
            mapping = characters.validate_mapping(target, mapping or characters.auto_mapping(target))
            parameters = dict(common, target_mapping=mapping)
            motion.assert_fk_target(target, mapping)
            # Adapter computes first and restores animation on failure. No old
            # preview or current Action is touched until this candidate exists.
            from .text_motion import root_policy
            action = adapt(context, target, metadata, arrays, mapping=mapping,
                           name=title, settings=parameters, root_policy=root_policy(metadata))
            if record.get('id'):
                action['octap_asset_id'] = record['id']
            state = motion._preview_state(context)
            if state is not None and state['target'] == target:
                motion.cancel_preview(context)
                restore_preview_reference(context)
                _finish_preview(context)
            from_rest = resume_if_rest(context,target)
            old = motion.capture_animation(target)
            try:
                motion._set_action(target, action)
                target.animation_data.use_nla = old['use_nla']
                record_applied(target, action)
                target[PREVIOUS] = _backup(old, action)
                if old['action']:
                    old['action'].use_fake_user = True
            except Exception:
                motion.restore_animation(target, old)
                if from_rest:enter_rest(context,target)
                action.use_fake_user = True
                raise
            if target == original_target:
                settings.action_name = action.name
                context.scene.frame_start = math.floor(action.frame_range[0])
                context.scene.frame_end = max(context.scene.frame_start, math.ceil(action.frame_range[1]))
            result['applied'].append({'target': target.name, 'action': action.name})
        except Exception as exc:
            result['skipped'].append({'target': getattr(target, 'name', '未知角色'), 'reason': str(exc)})
    settings.preview_active = motion.preview_active(context)
    context.view_layer.update()
    if len(result['applied']) == 1 and not result['skipped']:
        row = result['applied'][0]
        message = '已应用到 ' + row['target'] + '：' + row['action']
    else:
        message = '已应用 ' + str(len(result['applied'])) + ' 个角色'
        if result['skipped']:
            message += '；跳过：' + '；'.join(row['target'] + '（' + row['reason'] + '）' for row in result['skipped'])
    ui_state.set_status(context, message, error=not result['applied'])
    return result


def apply_asset(context, asset_id='', asset_path='', targets=None, replace_stale=False, *, record=None):
    from .licensing import require_authorized
    require_authorized()
    from . import library_actions
    if record is None:
        record = library_actions._selected(context, asset_id, asset_path)
    if not record.get('available') and not record.get('canonical_recoverable'):
        raise ValueError('资产缺失或损坏，请重新导入')
    metadata, arrays = library_actions._canonical(record, context)
    return _apply_data(context, record, metadata, arrays, targets, replace_stale)


def apply_generated(context, motion_path='', metadata=None, targets=None, replace_stale=False):
    from .licensing import require_authorized
    require_authorized()
    from .motion_asset import read_asset
    settings = context.scene.octap_motion
    path = motion_path or settings.generated_motion_path
    if not path:
        raise ValueError('尚无可应用的生成结果')
    if metadata is None:
        try:
            metadata = json.loads(settings.generated_metadata_json or '{}')
        except (TypeError, ValueError):
            metadata = {}
    canonical, arrays = read_asset(path)
    record = {'title': metadata.get('title') or settings.action_name or '生成动作'}
    return _apply_data(context, record, canonical, arrays, targets, replace_stale)


def _require_action(target, action):
    if action is None or action not in applied_actions(target):
        raise ValueError('请选择此角色的已应用动作')


def switch_action(context, target, action):
    from . import motion, ui_state
    from .operators import restore_preview_reference
    _require_action(target, action)
    state = motion._preview_state(context)
    if state is not None and state['target'] == target:
        motion.cancel_preview(context)
        restore_preview_reference(context)
        _finish_preview(context)
    resume_if_rest(context,target)
    state_before = motion.capture_animation(target)
    old = state_before['action']
    use_nla = target.animation_data.use_nla if target.animation_data else True
    if old:
        old.use_fake_user = True
    motion._set_action(target, action)
    target.animation_data.use_nla = use_nla
    record_applied(target, action)
    if old != action:
        target[PREVIOUS] = _backup(state_before, action)
    if context.scene.octap_motion.target == target:
        context.scene.octap_motion.action_name = action.name
    context.view_layer.update()
    ui_state.set_status(context, '已切换：' + action.name)
    return action


def rename_action(target, action, title):
    _require_action(target, action)
    title = title.strip()
    if not title:
        raise ValueError('请输入动作名称')
    record_applied(target, action)
    action.name = title
    return action


def remove_action(context, target, action):
    from . import motion
    from .operators import restore_preview_reference
    _require_action(target, action)
    identifier = action.get(ACTION_ID) or uuid.uuid4().hex
    action[ACTION_ID] = identifier
    state = motion._preview_state(context)
    if state is not None and state['target'] == target:
        motion.cancel_preview(context)
        restore_preview_reference(context)
        _finish_preview(context)
    if target.animation_data and target.animation_data.action == action:
        target.animation_data.action = None
    action.use_fake_user = True
    _write_ids(target, ASSIGNED, [item for item in _ids(target, ASSIGNED) if item != identifier])
    _write_ids(target, REMOVED, _ids(target, REMOVED) + [identifier])
    context.view_layer.update()
    return action


def add_to_timeline(context, target, action, frame=None):
    from . import motion
    from .motion_asset_blender import _resolve_slot
    _require_action(target, action)
    if motion.preview_active(context):
        raise ValueError('请先应用或取消当前预览，再加入时间线')
    data = target.animation_data_create()
    old = data.action
    slot = _resolve_slot(target, action)
    track = data.nla_tracks.new()
    track.name = 'OcTap · ' + action.name
    try:
        strip = track.strips.new(action.name, int(context.scene.frame_current if frame is None else frame), action)
        if slot is not None and hasattr(strip, 'action_slot'):
            strip.action_slot = slot
        strip.use_auto_blend = False
        blend = min(6., max(0., (float(strip.frame_end) - float(strip.frame_start)) / 2.))
        strip.blend_in = strip.blend_out = blend
        strip.blend_type = 'REPLACE'
        strip.extrapolation = 'NOTHING'
        action.use_fake_user = True
        if old:
            old.use_fake_user = True
        # The active Action would override NLA. Retain it in the character list
        # while unassigning it so the newly requested timeline can play.
        data.action = None
        data.use_nla = True
        context.view_layer.update()
        return strip
    except Exception:
        data.nla_tracks.remove(track)
        raise


_CLASSES = ()


def register():
    global _CLASSES
    import bpy
    from bpy.props import StringProperty, EnumProperty, BoolProperty

    class OM_OT_CharacterAction(bpy.types.Operator):
        bl_idname = 'octap_motion.character_action'
        bl_label = '角色动作'
        bl_options = {'REGISTER', 'UNDO'}
        action: EnumProperty(items=[(key, label, '') for key, label in
                                   [('SWITCH', '切换'), ('RENAME', '重命名'), ('REMOVE', '移出角色'), ('NLA', '加入时间线'),
                                    ('REST','回到绑定姿态'),('RESUME','恢复动作'),('PREVIOUS','恢复应用前')]])
        action_name: StringProperty(options={'HIDDEN'})
        title: StringProperty(name='名称')

        def invoke(self, context, event):
            if self.action == 'RENAME':
                self.title = self.action_name
                return context.window_manager.invoke_props_dialog(self, width=420)
            return self.execute(context)

        def execute(self, context):
            try:
                if self.action == 'PREVIOUS':
                    # Restoring the exact saved Action does not run the FK
                    # adapter. Compatible native actions can use partial rigs.
                    from .target_sync import resolve_target, require_target
                    target = require_target(context, resolve_target(context))
                else:
                    from .operators import _target
                    target = _target(context)
                action = bpy.data.actions.get(self.action_name)
                if self.action in {'REST','RESUME','PREVIOUS'}:
                    from . import motion,ui_state
                    if context.scene.octap_motion.busy or motion.preview_active(context):
                        raise ValueError('请先结束当前任务或动作预览')
                    if self.action=='REST':enter_rest(context,target)
                    elif self.action=='RESUME':resume_if_rest(context,target)
                    else:restore_previous(context,target)
                    current=target.animation_data.action if target.animation_data else None
                    context.scene.octap_motion.action_name=current.name if current else ''
                    ui_state.set_status(context,{'REST':'已回到绑定姿态','RESUME':'已恢复角色状态','PREVIOUS':'已恢复应用前状态'}[self.action])
                elif self.action == 'SWITCH':
                    switch_action(context, target, action)
                elif self.action == 'RENAME':
                    rename_action(target, action, self.title)
                    if target.animation_data and target.animation_data.action == action:
                        context.scene.octap_motion.action_name = action.name
                elif self.action == 'REMOVE':
                    remove_action(context, target, action)
                elif self.action == 'NLA':
                    add_to_timeline(context, target, action)
                return {'FINISHED'}
            except Exception as exc:
                from .ui_state import set_status
                set_status(context, str(exc), error=True)
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}

    class OM_OT_ApplyResult(bpy.types.Operator):
        bl_idname = 'octap_motion.apply_result'
        bl_label = '应用到角色'
        bl_options = {'REGISTER', 'UNDO'}
        kind: EnumProperty(items=[('ASSET', '动作库', ''), ('GENERATED', '生成结果', '')])
        asset_id: StringProperty(options={'HIDDEN'})
        multi: BoolProperty(default=False, options={'HIDDEN'})
        replace_stale: BoolProperty(name='使用当前参数覆盖预览', default=False)

        def invoke(self, context, event):
            from . import ui_state
            if ui_state.preview_stale(context):
                self.replace_stale = True
                return context.window_manager.invoke_props_dialog(self, width=460)
            return self.execute(context)

        def draw(self, context):
            self.layout.label(text='当前预览参数已变化，重新适配会覆盖预览。')
            self.layout.prop(self, 'replace_stale')

        def execute(self, context):
            try:
                targets = selected_targets(context) if self.multi else None
                kwargs = {'targets': targets, 'replace_stale': self.replace_stale}
                result = (apply_generated(context, **kwargs) if self.kind == 'GENERATED'
                          else apply_asset(context, asset_id=self.asset_id, **kwargs))
                if not result['applied']:
                    raise ValueError('；'.join(row['target'] + '：' + row['reason'] for row in result['skipped']))
                return {'FINISHED'}
            except Exception as exc:
                from .ui_state import set_status
                set_status(context, str(exc), error=True)
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}

    _CLASSES = (OM_OT_CharacterAction, OM_OT_ApplyResult)
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    global _CLASSES
    import bpy
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    _CLASSES = ()
