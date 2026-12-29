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
    rows = tuple((item['id'], item['name'], bool(item.get('is_current')))
                 for item in state.get('devices', ()))
    manager = bpy.context.window_manager
    if manager is None:
        return
    identity = manager.as_pointer()
    if rows == _device_rows and identity == _device_manager and len(manager.isb_license_devices) == len(rows):
        return
    manager.isb_license_devices.clear()
    for device_id, name, current in rows:
        item = manager.isb_license_devices.add()
        item.device_id, item.label, item.is_current = device_id, name, current
    manager.isb_license_device_index = min(manager.isb_license_device_index, max(0, len(rows)-1))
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
                    if area.type=='VIEW_3D':
                        from .generate_0250 import host_ui,card
                        host_ui.show_resources(bpy.context,account=True)
                        manager.isb_devices_expanded=True
                        bpy.ops.isb_gen250.refresh_devices()
                        return
                    bpy.ops.isb.open_settings(native=True)
                    manager.isb_devices_expanded=True
                    bpy.ops.isb_gen250.refresh_devices()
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
                manager.isb_activation_code = ''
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
                    manager.isb_activation_code = ''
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
        manager.isb_activation_code = ''


def can_unbind_current(state):
    return bool(state.get('management_available') and not state.get('busy')
                and (state.get('binding_id') or state.get('active')))


def draw_authorization(layout, context):
    """Read one account snapshot for both the status and all actions."""
    state = licensing.get_state()
    active = state['active']
    busy = bool(state.get('busy'))
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    if active:
        row.label(text=(f"{_PLANS.get(state.get('plan'), '')}  ·  "
                        f"设备 {state.get('devices_used', 0)}/{state.get('max_devices', 0)}  ·  永久授权"))
        actions = row.row(align=True)
        actions.alignment = 'RIGHT'
        actions.enabled = can_unbind_current(state)
        actions.operator('isb.manage_license_devices', text='管理设备', depress=context.window_manager.isb_devices_expanded)
        actions.operator('isb.deactivate_license_device', text='解绑本机')
    else:
        row.alignment = 'LEFT'
        row.label(text='激活码')
        entry = row.row(align=True)
        entry.ui_units_x = 10
        entry.enabled = not busy
        entry.prop(context.window_manager, 'isb_activation_code', text='')
        activate = row.row(align=True)
        activate.ui_units_x = 4
        activate.enabled = not busy
        activate.operator('isb.activate_license', text='激活')
        unbind = row.row(align=True)
        unbind.ui_units_x = 5
        unbind.enabled = can_unbind_current(state)
        unbind.operator('isb.deactivate_license_device', text='解绑本机')
        if state.get('management_available'):
            devices = row.row(align=True)
            devices.enabled = not busy
            devices.operator('isb.manage_license_devices', text='管理设备', depress=context.window_manager.isb_devices_expanded)
    if context.window_manager.isb_devices_expanded and state.get('management_available'):
        for device in state.get('devices', ()):
            row=layout.row(align=True)
            row.label(text=device['name']+(' · 本机' if device.get('is_current') else ''))
            if not device.get('is_current'):
                row.enabled=not state.get('busy')
                row.operator_context='INVOKE_DEFAULT'
                row.operator('isb.deactivate_license_device',text='解绑').device_id=device['id']
        row=layout.row()
        row.enabled=not state.get('busy')
        row.operator('isb_gen250.refresh_devices',text='刷新设备',icon='FILE_REFRESH')
        if not active:row.operator('isb.retry_license_activation',text='激活本机')
    if _last_error and state.get('message') and not state.get('busy'):
        layout.label(text=state['message'], icon='ERROR')
    return active


def draw_support(layout):
    row = layout.row(align=True)
    row.alignment = 'LEFT'
    row.label(text='客服vx：octaptor')
    row.operator('isb.copy_support_contact', text='', icon='COPYDOWN')


class ISB_OT_copy_support_contact(bpy.types.Operator):
    bl_idname = 'isb.copy_support_contact'
    bl_label = '复制客服微信'
    bl_description = '复制 octaptor'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        context.window_manager.clipboard = 'octaptor'
        self.report({'INFO'}, '已复制 octaptor')
        return {'FINISHED'}


class ISB_LicenseDevice(bpy.types.PropertyGroup):
    device_id: StringProperty(options={'SKIP_SAVE'})
    label: StringProperty(options={'SKIP_SAVE'})
    is_current: BoolProperty(options={'SKIP_SAVE'})


class ISB_UL_license_devices(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
        row = layout.row(align=True)
        row.label(text=item.label + (' · 本机' if item.is_current else ''), icon='DESKTOP')
        action = row.row(align=True)
        action.alignment = 'RIGHT'
        action.enabled = not licensing.get_state().get('busy')
        action.operator('isb.deactivate_license_device', text='解绑').device_id = item.device_id


class ISB_OT_activate_license(bpy.types.Operator):
    bl_idname = 'isb.activate_license'
    bl_label = '激活'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        return _request(self, licensing.activate, context.window_manager.isb_activation_code)


class ISB_OT_retry_license_activation(bpy.types.Operator):
    bl_idname = 'isb.retry_license_activation'
    bl_label = '激活本机'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        return _request(self, licensing.retry_activate)


class ISB_OT_manage_license_devices(bpy.types.Operator):
    bl_idname = 'isb.manage_license_devices'
    bl_label = '管理设备'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        wm=context.window_manager
        if wm.isb_devices_expanded:
            wm.isb_devices_expanded=False
        elif licensing.get_state().get('management_available'):
            wm.isb_devices_expanded=True
            if bpy.app.online_access and not licensing.get_state().get('busy'):
                return _request(self, licensing.list_devices)
        return {'FINISHED'}


class ISB_OT_deactivate_license_device(bpy.types.Operator):
    bl_idname = 'isb.deactivate_license_device'
    bl_label = '解绑设备'
    bl_options = {'INTERNAL'}
    device_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        label='解绑所选设备' if self.device_id else '解绑本机'
        return context.window_manager.invoke_confirm(self,event,title=label,message='解绑后，该设备需重新激活才能使用授权功能。',confirm_text='解绑')

    def execute(self, context):
        return _request(self, licensing.deactivate, self.device_id or None)


CLASSES = (ISB_LicenseDevice, ISB_UL_license_devices, ISB_OT_activate_license,
           ISB_OT_retry_license_activation, ISB_OT_manage_license_devices,
           ISB_OT_deactivate_license_device, ISB_OT_copy_support_contact)


def register():
    global _registered, _device_rows, _device_manager, _display_state, _last_error
    bpy.types.WindowManager.isb_devices_expanded = BoolProperty(default=False,options={'SKIP_SAVE'})
    bpy.types.WindowManager.isb_activation_code = StringProperty(
        name='激活码', subtype='PASSWORD', options={'SKIP_SAVE'})
    bpy.types.WindowManager.isb_license_devices = CollectionProperty(
        type=ISB_LicenseDevice, options={'SKIP_SAVE'})
    bpy.types.WindowManager.isb_license_device_index = IntProperty(default=0, min=0, options={'SKIP_SAVE'})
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
    for name in ('isb_devices_expanded','isb_activation_code', 'isb_license_devices', 'isb_license_device_index'):
        if hasattr(bpy.types.WindowManager, name):
            delattr(bpy.types.WindowManager, name)
