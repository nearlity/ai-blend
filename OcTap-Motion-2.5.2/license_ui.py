"""Small Blender UI for the asynchronous, scene-independent license service."""
import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, IntProperty, StringProperty

from . import licensing

_registered = False
_dialog_open = False
_request_window = None
_device_rows = None
_device_manager = None
_display_state = None
_last_error = False
_PLANS = {'basic': '基础', 'standard': '标准', 'pro': 'Pro', 'team': 'Team'}


def _online():
    if not bpy.app.online_access:
        raise ValueError('请先允许 Blender 联网')


def _request(operator, action, *args):
    global _request_window, _last_error
    try:
        _online()
        if not action(*args):
            return {'CANCELLED'}
        window = bpy.context.window
        _request_window = window.as_pointer() if window else None
        _last_error = False
    except (ValueError, RuntimeError) as exc:
        operator.report({'ERROR'}, str(exc))
        return {'CANCELLED'}
    return {'FINISHED'}


def _redraw():
    manager = bpy.context.window_manager
    if manager is not None:
        for window in manager.windows:
            for area in window.screen.areas:
                if area.type in {'PREFERENCES', 'VIEW_3D'}:
                    area.tag_redraw()


def _sync_devices(state):
    global _device_rows, _device_manager
    rows = tuple((item['id'], item['name'], bool(item.get('is_current')), _seen_date(item))
                 for item in state.get('devices', ()))
    manager = bpy.context.window_manager
    if manager is None:
        return
    identity = manager.as_pointer()
    if rows == _device_rows and identity == _device_manager and len(manager.octap_motion_license_devices) == len(rows):
        return
    manager.octap_motion_license_devices.clear()
    for device_id, name, current, seen in rows:
        item = manager.octap_motion_license_devices.add()
        item.device_id, item.label, item.is_current = device_id, name, current
        item.seen_date = seen
    manager.octap_motion_license_device_index = min(manager.octap_motion_license_device_index, max(0, len(rows)-1))
    _device_rows = rows
    _device_manager = identity


def _show_devices():
    if _dialog_open or bpy.app.background:
        return
    manager = bpy.context.window_manager
    if manager is None:
        return
    windows = list(manager.windows)
    windows.sort(key=lambda window: window.as_pointer() != _request_window)
    for window in windows:
        area = next((item for item in window.screen.areas if item.type in {'PREFERENCES', 'VIEW_3D'}), None)
        if area is not None:
            try:
                with bpy.context.temp_override(window=window, area=area):
                    result = bpy.ops.octap_motion.manage_license_devices('INVOKE_DEFAULT')
                if result == {'RUNNING_MODAL'}:
                    return
            except RuntimeError:
                # Another modal UI may temporarily own this window.
                continue


def _tick():
    global _display_state, _last_error, _device_rows
    if not _registered:
        return None
    for event in licensing.poll():
        _last_error = not bool(event.get('ok'))
        if event.get('action') == 'activate' and event.get('ok'):
            manager = bpy.context.window_manager
            if manager is not None:
                manager.octap_motion_activation_code = ''
        if (event.get('action') == 'activate' and event.get('code') in {'DEVICE_LIMIT', 'UPDATE_EXPIRED'}
                and licensing.get_state().get('management_available')):
            _show_devices()
        if event.get('action') == 'deactivate' and event.get('ok'):
            state = licensing.get_state()
            if state.get('management_available') and bpy.app.online_access:
                licensing.list_devices()
            elif not state.get('management_available'):
                manager = bpy.context.window_manager
                if manager is not None:
                    manager.octap_motion_activation_code = ''
    state = licensing.get_state()
    _sync_devices(state)
    display = (state.get('active'), state.get('busy'), state.get('message'), state.get('plan'),
               state.get('devices_used'), state.get('max_devices'), state.get('updates_until'), _device_rows)
    if display != _display_state:
        _display_state = display
        _redraw()
    if bpy.app.online_access and not state.get('busy') and state.get('refresh_due'):
        licensing.refresh()
    return .25 if state.get('busy') else 1.


@persistent
def _loaded(*args):
    # Blender replaces UI data on load; authorization remains in the service.
    global _dialog_open, _request_window, _device_rows, _device_manager, _display_state
    _dialog_open = False
    _request_window = _device_rows = _device_manager = _display_state = None
    manager = bpy.context.window_manager
    if manager is not None:
        manager.octap_motion_activation_code = ''


def draw_authorization(layout, context):
    """Return active state; read cached state only, never perform I/O in draw."""
    state = licensing.get_state()
    active = licensing.is_active()
    if active:
        plan = _PLANS.get(state.get('plan'), '')
        devices = f"设备 {state.get('devices_used', 0)}/{state.get('max_devices', 0)}"
        if context.area and context.area.type == 'PREFERENCES':
            status = f'{plan} · {devices} · 永久使用'
        else:
            updates_until = state.get('updates_until', '')
            entitlement = '永久授权' if updates_until == '9999-12-31' else f'更新至 {updates_until}'
            status = f'{plan}  ·  {devices}  ·  {entitlement}'
        row = layout.row(align=True)
        row.label(text=status)
        actions = row.row(align=True)
        actions.alignment = 'RIGHT'
        actions.enabled = not state.get('busy')
        actions.operator('octap_motion.manage_license_devices', text='管理设备')
        actions.operator('octap_motion.deactivate_license_device', text='解绑本机')
    else:
        row = layout.row(align=True)
        row.enabled = not state.get('busy')
        row.prop(context.window_manager, 'octap_motion_activation_code', text='')
        action = row.row(align=True)
        action.alignment = 'RIGHT'
        action.ui_units_x = 4
        action.operator('octap_motion.activate_license', text='处理中…' if state.get('busy') else '激活')
        if state.get('management_available'):
            # Expired update/offline leases must not hide device management
            # after a restart. These credentials do not authorize production.
            actions = layout.row(align=True)
            actions.alignment = 'RIGHT'
            actions.enabled = not state.get('busy')
            actions.operator('octap_motion.manage_license_devices', text='管理设备')
            if state.get('binding_id'):
                actions.operator('octap_motion.deactivate_license_device', text='解绑本机')
    if _last_error and state.get('message') and not state.get('busy'):
        layout.label(text=state['message'], icon='ERROR')
    return active


def draw_preferences(layout, context):
    active = draw_authorization(layout, context)
    support = layout.row(align=True)
    support.alignment = 'LEFT'
    support.label(text='有问题添加客服 vx：Octaptor')
    support.operator('octap_motion.copy_support_contact', text='', icon='COPYDOWN')
    return active


def draw_activation(layout, context):
    layout.operator('octap_motion.open_license_preferences', text='激活', icon='KEYINGSET')


class OM_OT_open_license_preferences(bpy.types.Operator):
    bl_idname = 'octap_motion.open_license_preferences'
    bl_label = '激活'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        bpy.ops.preferences.addon_show(module=__package__)
        return {'FINISHED'}


class OM_OT_copy_support_contact(bpy.types.Operator):
    bl_idname = 'octap_motion.copy_support_contact'
    bl_label = '复制客服微信'
    bl_description = '复制客服微信'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        context.window_manager.clipboard = 'Octaptor'
        self.report({'INFO'}, '已复制')
        return {'FINISHED'}


def _seen_date(item):
    from datetime import datetime
    try:
        dt = datetime.fromisoformat(item.get('last_seen', '').replace('Z', '+00:00'))
        return dt.astimezone().strftime('%Y-%m-%d') if dt.tzinfo else dt.strftime('%Y-%m-%d')
    except (ValueError, OverflowError, OSError):
        return ''


class OM_LicenseDevice(bpy.types.PropertyGroup):
    device_id: StringProperty(options={'SKIP_SAVE'})
    label: StringProperty(options={'SKIP_SAVE'})
    is_current: BoolProperty(options={'SKIP_SAVE'})
    seen_date: StringProperty(options={'SKIP_SAVE'})


class OM_UL_license_devices(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
        row = layout.row(align=True)
        row.label(text=item.label + (' · 本机' if item.is_current else ''), icon='DESKTOP')
        if item.seen_date:
            row.label(text=item.seen_date)
        action = row.row(align=True)
        action.alignment = 'RIGHT'
        action.enabled = not licensing.get_state().get('busy')
        action.operator('octap_motion.deactivate_license_device', text='解绑').device_id = item.device_id


class OM_OT_activate_license(bpy.types.Operator):
    bl_idname = 'octap_motion.activate_license'
    bl_label = '激活'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        return _request(self, licensing.activate, context.window_manager.octap_motion_activation_code)


class OM_OT_retry_license_activation(bpy.types.Operator):
    bl_idname = 'octap_motion.retry_license_activation'
    bl_label = '激活本机'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        return _request(self, licensing.retry_activate)


class OM_OT_manage_license_devices(bpy.types.Operator):
    bl_idname = 'octap_motion.manage_license_devices'
    bl_label = '管理设备'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        global _dialog_open
        if not licensing.get_state().get('management_available'):
            return {'CANCELLED'}
        if not licensing.get_state().get('busy'):
            result = _request(self, licensing.list_devices)
            if result != {'FINISHED'}:
                return result
        result = context.window_manager.invoke_props_dialog(self, width=400, confirm_text='关闭')
        _dialog_open = result == {'RUNNING_MODAL'}
        return result

    def draw(self, context):
        state = licensing.get_state()
        layout = self.layout
        row = layout.row(align=True)
        row.label(text=f"设备 {state.get('devices_used', 0)} / {state.get('max_devices', 0)}")
        count = len(context.window_manager.octap_motion_license_devices)
        full = bool(state.get('max_devices') and state.get('devices_used', 0) >= state['max_devices']
                    and not any(d.get('is_current') for d in state.get('devices', ())))
        if state.get('activation_pending') and full:
            layout.label(text='名额已满，核对设备名和最近使用日期后解绑旧机。', icon='INFO')
        elif state.get('activation_pending') and count and not state.get('busy'):
            layout.label(text='已有空余名额，可以激活本机。')
        if count:
            visible_rows = min(count, 5)
            layout.template_list('OM_UL_license_devices', '', context.window_manager,
                                 'octap_motion_license_devices', context.window_manager,
                                 'octap_motion_license_device_index', rows=visible_rows, maxrows=visible_rows)
        if not licensing.is_active() and state.get('activation_pending'):
            row = layout.row()
            row.enabled = not state.get('busy') and not full
            row.operator('octap_motion.retry_license_activation', text='激活本机')
        if state.get('busy'):
            layout.label(text='处理中…')
        elif _last_error and state.get('message'):
            layout.label(text=state['message'], icon='ERROR')

    def execute(self, context):
        global _dialog_open
        _dialog_open = False
        return {'FINISHED'}

    def cancel(self, context):
        global _dialog_open
        _dialog_open = False


class OM_OT_deactivate_license_device(bpy.types.Operator):
    bl_idname = 'octap_motion.deactivate_license_device'
    bl_label = '解绑设备'
    bl_description = '确认后解除所选设备与当前授权的绑定'
    bl_options = {'INTERNAL'}
    device_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        state = licensing.get_state()
        target = self.device_id or state.get('binding_id')
        remote = next((d for d in state.get('devices', ()) if d['id'] == target), None)
        if state.get('busy') or not target or (remote is None and target != state.get('binding_id')):
            self.report({'WARNING'}, '请刷新设备列表后重试')
            return {'CANCELLED'}
        self.device_id = target
        # Clicking an operator inside a UIList does not select its row.
        # Match the highlighted machine to the actual confirmation target.
        manager = context.window_manager
        for index, row in enumerate(manager.octap_motion_license_devices):
            if row.device_id == target:
                manager.octap_motion_license_device_index = index
                break
        label = '本机' if not remote or remote.get('is_current') else remote['name']
        date = _seen_date(remote) if remote else ''
        return context.window_manager.invoke_confirm(
            self, event, title='确认解绑设备', confirm_text='确认解绑',
            message=label + (' · 最近使用 ' + date if date else ''), icon='WARNING')

    def execute(self, context):
        state = licensing.get_state()
        if (self.device_id and self.device_id != state.get('binding_id')
                and not any(d['id'] == self.device_id for d in state.get('devices', ()))):
            self.report({'WARNING'}, '设备列表已变化，请重新选择')
            return {'CANCELLED'}
        return _request(self, licensing.deactivate, self.device_id or None)


CLASSES = (OM_OT_open_license_preferences, OM_OT_copy_support_contact, OM_LicenseDevice, OM_UL_license_devices, OM_OT_activate_license,
           OM_OT_retry_license_activation, OM_OT_manage_license_devices,
           OM_OT_deactivate_license_device)


def register():
    global _registered, _device_rows, _device_manager, _display_state, _last_error
    bpy.types.WindowManager.octap_motion_activation_code = StringProperty(
        name='激活码', subtype='PASSWORD', options={'SKIP_SAVE'})
    bpy.types.WindowManager.octap_motion_license_devices = CollectionProperty(
        type=OM_LicenseDevice, options={'SKIP_SAVE'})
    bpy.types.WindowManager.octap_motion_license_device_index = IntProperty(default=0, min=0, options={'SKIP_SAVE'})
    _device_rows = _device_manager = _display_state = None
    _last_error = False
    licensing.start()
    _registered = True
    if _loaded not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_loaded)
    bpy.app.timers.register(_tick, first_interval=.25, persistent=True)


def unregister():
    global _registered, _dialog_open, _request_window, _device_rows, _device_manager, _display_state, _last_error
    _registered = _dialog_open = _last_error = False
    _request_window = _device_rows = _device_manager = _display_state = None
    licensing.stop()
    if _loaded in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_loaded)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    for name in ('octap_motion_activation_code', 'octap_motion_license_devices', 'octap_motion_license_device_index'):
        if hasattr(bpy.types.WindowManager, name):
            delattr(bpy.types.WindowManager, name)
