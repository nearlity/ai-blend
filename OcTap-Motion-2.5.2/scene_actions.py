"""Choose a scene character's own Actions and reuse reversible retargeting."""
from contextlib import contextmanager
import json
import math
import re

_BONE_PATH = re.compile(r'^pose\.bones\[("(?:[^"\\]|\\.)*")\]')
_ENUM_ITEMS = []
_CLASSES = ()


def _curves(action, slot):
    from .compat import action_curves
    return list(action_curves(action, slot, require_slot=True))


def readable_action(source, action, slot=None):
    """Reject other objects' channels; never mutate an Action to inspect it."""
    if source is None or source.type != 'ARMATURE' or action is None:
        return False
    try:
        bones = set(source.data.bones.keys())
        keyed = []
        for curve in _curves(action, slot):
            if not curve.keyframe_points:
                continue
            match = _BONE_PATH.match(curve.data_path)
            if match:
                keyed.append(json.loads(match[1]))
        return bool(keyed) and all(name in bones for name in keyed)
    except (ValueError, TypeError, AttributeError, ReferenceError):
        return False


def _slot(source, action):
    from .motion_asset_blender import _resolve_slot
    try:
        return _resolve_slot(source, action)
    except ValueError:
        return None


def actions_for_source(source):
    """Current, registered and NLA Actions only, with their actual object slot."""
    if source is None or source.type != 'ARMATURE':
        return []
    from .character_actions import applied_actions
    data = source.animation_data
    rows, seen = [], set()

    def add(action, origin, slot=None):
        if action is None:
            return
        slot = slot or _slot(source, action)
        identifier = getattr(slot, 'identifier', '')
        identity = (action.name, identifier)
        if identity in seen or not readable_action(source, action, slot):
            return
        curves = _curves(action, slot)
        times = [float(point.co.x) for curve in curves for point in curve.keyframe_points]
        if not times:
            return
        start, end = min(times), max(times)
        moving = any(len(curve.keyframe_points) > 1 and
                     max(float(point.co.y) for point in curve.keyframe_points) -
                     min(float(point.co.y) for point in curve.keyframe_points) > 1e-5
                     for curve in curves)
        rows.append({'action': action, 'slot': slot, 'slot_identifier': identifier,
                     'origin': origin, 'start': start, 'end': end, 'moving': moving,
                     'key': json.dumps([action.name, identifier], ensure_ascii=False)})
        seen.add(identity)

    if data:
        add(data.action, '当前动作', getattr(data, 'action_slot', None))
    for action in applied_actions(source):
        add(action, '已应用')
    if data:
        for track in data.nla_tracks:
            for strip in track.strips:
                add(strip.action, '时间线', getattr(strip, 'action_slot', None))
    return rows


def selected_entry(settings):
    rows = actions_for_source(settings.source)
    selected = getattr(settings, 'source_action', None)
    identifier = getattr(settings, 'source_action_slot', '')
    exact = next((row for row in rows if row['action'] == selected
                  and (not identifier or row['slot_identifier'] == identifier)), None)
    # A stale global Action pointer must not keep sampling an unrelated/static
    # import after a different source character or current Action was chosen.
    return exact or (rows[0] if rows else None)


def _select(settings, row):
    settings.source_action = row['action'] if row else None
    if hasattr(settings, 'source_action_slot'):
        settings.source_action_slot = row['slot_identifier'] if row else ''


def source_changed(settings, context):
    rows = actions_for_source(settings.source)
    _select(settings, rows[0] if rows else None)


@contextmanager
def _evaluating(source, row):
    from . import motion
    saved = motion.capture_animation(source)
    try:
        data = source.animation_data_create()
        data.action = row['action']
        if row['slot'] is not None:
            data.action_slot = row['slot']
        data.use_nla = False
        data.action_blend_type, data.action_influence = 'REPLACE', 1.
        yield
    finally:
        motion.restore_animation(source, saved)


def preview(context, apply=False, replace_stale=False):
    """Sample the chosen source slot, then preview/commit through existing code."""
    from .licensing import require_authorized
    require_authorized()
    from . import character_actions, motion, motion_export, ui_state
    from .operators import (_target, retarget_settings, _start_bake,
                            _bump_preview_revision, _reference_from_asset)
    settings = context.scene.octap_motion
    character_actions.ensure_replace_allowed(context, replace_stale)
    target = _target(context)
    row = selected_entry(settings)
    if row is None:
        raise ValueError('来源角色没有可读取的动作，请先为它导入或应用动作')
    source = settings.source
    count = math.ceil(row['end'] - row['start']) + 1
    if count > 1800 and apply:
        raise ValueError('长动作请先预览，后台烘焙完成后导入并应用')
    _select(settings, row)
    with _evaluating(source, row):
        if count > 1800:
            _start_bake(context, target, retarget_settings(context), source=source,
                        source_action=row['action'])
            return None
        action = motion_export.retarget(context, source, target, row['action'], retarget_settings(context))
    motion.begin_preview(context, target, action)
    _bump_preview_revision(context)
    _reference_from_asset(context, {})
    settings.preview_active = True
    settings.action_name = row['action'].name
    ui_state.capture_preview(context, source=source.name, source_action=row['action'].name)
    recipe = ui_state._recipe(context)
    recipe['source_action_slot'] = row['slot_identifier']
    settings.preview_recipe_json = json.dumps(recipe, ensure_ascii=False, sort_keys=True)
    ui_state.set_status(context, '预览：' + source.name + ' → ' + target.name)
    if apply:
        return character_actions.commit_preview(context, settings.action_name, replace_stale=True)
    return action


def _recipe_source(recipe):
    import bpy
    source = bpy.data.objects.get(recipe.get('source', ''))
    action = bpy.data.actions.get(recipe.get('source_action', ''))
    if source is None or action is None:
        raise ValueError('来源角色或动作已移除，请重新选择')
    identifier = recipe.get('source_action_slot', '')
    slot = next((slot for slot in action.slots if slot.identifier == identifier), None)
    if identifier and slot is None:
        raise ValueError('来源动作槽已移除，请重新选择')
    slot = slot or _slot(source, action)
    if not readable_action(source, action, slot):
        raise ValueError('来源动作与角色骨架不一致，请重新选择')
    return source, {'action': action, 'slot': slot}


def retarget_recipe(context, recipe, parameters):
    """Refresh the recorded scene source slot even after the source UI changes."""
    from .licensing import require_authorized
    require_authorized()
    from . import motion_export
    source, row = _recipe_source(recipe)
    with _evaluating(source, row):
        action = row['action']
        return motion_export.retarget(context, source, context.scene.octap_motion.target, action, parameters)


def start_bake_recipe(context, recipe, parameters):
    """Snapshot a long scene Action in its recorded slot, then restore the UI."""
    from .licensing import require_authorized
    require_authorized()
    from .operators import _target, _start_bake
    source, row = _recipe_source(recipe)
    with _evaluating(source, row):
        return _start_bake(context, _target(context), parameters, source=source,
                           source_action=row['action'])


def draw(layout, context):
    settings = context.scene.octap_motion
    layout.prop(settings, 'source', text='来源角色')
    if settings.source is None:
        layout.label(text='选择场景里已有动作的角色')
        return
    row = selected_entry(settings)
    if row is None:
        layout.label(text='此角色尚无动作', icon='INFO')
        return
    line = layout.row(align=True)
    line.operator('octap_motion.scene_action_select', text='切换动作', icon='ACTION')
    op = line.operator('octap_motion.scene_action_select', text='', icon='FILE_REFRESH')
    op.current = True
    length = row['end'] - row['start']
    layout.label(text=row['origin'] + (' · 静态姿势' if not row['moving'] else f' · {math.ceil(length) + 1} 帧'))
    if not row['moving']:
        layout.label(text='此动作只有固定姿势', icon='INFO')
    layout.label(text='应用到：' + (settings.target.name if settings.target else '请先选择目标角色'))
    line = layout.row(align=True)
    line.enabled = bool(settings.target) and not settings.busy
    line.operator('octap_motion.scene_action', text='预览', icon='PLAY')
    op = line.operator('octap_motion.scene_action', text='应用', icon='CHECKMARK')
    op.apply = True


def _enum_items(self, context):
    global _ENUM_ITEMS
    rows = actions_for_source(context.scene.octap_motion.source) if context else []
    _ENUM_ITEMS = [(row['key'], row['action'].name + ' · ' + row['origin'],
                    row['slot_identifier']) for row in rows]
    return _ENUM_ITEMS


def register():
    global _CLASSES
    import bpy
    from bpy.props import BoolProperty, EnumProperty

    class OM_OT_SceneActionSelect(bpy.types.Operator):
        bl_idname = 'octap_motion.scene_action_select'
        bl_label = '选择来源角色动作'
        bl_options = {'INTERNAL', 'UNDO'}
        bl_property = 'action_key'
        action_key: EnumProperty(items=_enum_items)
        current: BoolProperty(default=False, options={'HIDDEN'})

        def invoke(self, context, event):
            if self.current:
                source_changed(context.scene.octap_motion, context)
                return {'FINISHED'}
            context.window_manager.invoke_search_popup(self)
            return {'RUNNING_MODAL'}

        def execute(self, context):
            settings = context.scene.octap_motion
            row = next((row for row in actions_for_source(settings.source)
                        if row['key'] == self.action_key), None)
            if row is None:
                self.report({'ERROR'}, '来源角色或动作已改变，请重新选择')
                return {'CANCELLED'}
            _select(settings, row)
            return {'FINISHED'}

    class OM_OT_SceneAction(bpy.types.Operator):
        bl_idname = 'octap_motion.scene_action'
        bl_label = '场景角色动作'
        bl_options = {'REGISTER', 'UNDO'}
        apply: BoolProperty(default=False, options={'HIDDEN'})
        replace_stale: BoolProperty(name='使用当前参数覆盖预览', default=False)

        def invoke(self, context, event):
            from .ui_state import preview_stale
            if preview_stale(context):
                self.replace_stale = True
                return context.window_manager.invoke_props_dialog(self, width=460)
            return self.execute(context)

        def draw(self, context):
            self.layout.label(text='当前预览参数已变化，重新适配会覆盖预览。')
            self.layout.prop(self, 'replace_stale')

        def execute(self, context):
            try:
                preview(context, apply=self.apply, replace_stale=self.replace_stale)
                return {'FINISHED'}
            except Exception as exc:
                from .ui_state import set_status
                set_status(context, str(exc), error=True)
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}

    _CLASSES = (OM_OT_SceneActionSelect, OM_OT_SceneAction)
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    global _CLASSES
    import bpy
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    _CLASSES = ()
