"""Deferred GPU policy; manual choices persist and drawing only reads cache."""
import bpy

from . import log, runtime_status
from .runtime import dml_devices

AUTOMATIC = 1
# Both values use policy schema 1. Value 2 records explicit user ownership in
# the existing fixed Int field, without introducing a third hidden preference.
MANUAL = 2
_applying = False
_notified = False


def transition(use_gpu, version, auto_disabled, status):
    """Pure migration decision. Unknown hardware never changes preferences."""
    current = (use_gpu, version, auto_disabled, '')
    if not status or not status['ok'] or version >= MANUAL:
        return current
    hardware = status['selected'] is not None
    notice = '未检测到显卡，已改用 CPU'
    if version < AUTOMATIC:
        return hardware, AUTOMATIC, not hardware, '' if hardware else notice
    if not hardware and use_gpu:
        return False, AUTOMATIC, True, notice
    if hardware and auto_disabled:
        return True, AUTOMATIC, False, ''
    return current


def manual_change(prefs, context):
    """RNA update is also used by the checkbox; policy writes are guarded."""
    if not _applying:
        runtime_status.clear_cache()
        prefs.gpu_auto_disabled = False
        prefs.gpu_policy_version = MANUAL


def _notify_once(message):
    global _notified
    if not message or _notified:
        return
    _notified = True
    log.logger().info(message)
    if not bpy.app.background and bpy.context.window is not None:
        def draw(self, context):
            self.layout.label(text=message)
        bpy.context.window_manager.popup_menu(draw, title='OcTap Image3D', icon='INFO')


def apply_detection(prefs, status):
    global _applying
    use, version, automatic, message = transition(
        prefs.ai_use_gpu, prefs.gpu_policy_version, prefs.gpu_auto_disabled, status)
    _applying = True
    try:
        for field, value in (('ai_use_gpu', use), ('gpu_policy_version', version),
                             ('gpu_auto_disabled', automatic)):
            if getattr(prefs, field) != value:
                setattr(prefs, field, value)
    finally:
        _applying = False
    _notify_once(message)


def detect_after_register():
    status = dml_devices.detect_hardware()
    adapter = status['selected']
    if status['ok']:
        log.logger().info('GPU hardware: %s', adapter)
    else:
        log.logger().warning('GPU detection failed: %s', status['error'])
    addon = bpy.context.preferences.addons.get(__package__)
    if addon is not None:
        apply_detection(addon.preferences, status)
    return None


def label():
    status = dml_devices.cached_status()
    if not status or not status['ok']:
        return ''
    adapter = status['selected']
    return 'GPU：' + adapter['name'] if adapter else '未检测到硬件显卡'


def register():
    if not bpy.app.timers.is_registered(detect_after_register):
        bpy.app.timers.register(detect_after_register, first_interval=.1)


def unregister():
    if bpy.app.timers.is_registered(detect_after_register):
        bpy.app.timers.unregister(detect_after_register)
