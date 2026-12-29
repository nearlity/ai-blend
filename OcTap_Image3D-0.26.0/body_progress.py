"""Cooperative body preparation. Blender IDs are committed only on the main thread."""
import time
import uuid
from contextlib import nullcontext

import bpy

_tasks = {}
_ready = {}
_state = None


def snapshot():
    if _state is None or (not _state['active'] and time.monotonic() > _state['until']):
        return None
    return {key: value for key, value in _state.items() if key != 'until'}


def _redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _status(task, percent, stage, *, active=True, message=''):
    global _state
    task['percent'] = int(percent)
    key = task.get('key')
    label = '单面透视' if isinstance(key, tuple) and key and key[0] == 'perspective' else '体块'
    _state = dict(active=active, percent=int(percent), stage=stage, message=message,
                  label=label, object_name=task['name'], until=time.monotonic() + 2.)
    _redraw()


def active(key):
    return any(task['key'] == key for task in _tasks.values())


def take(token):
    """A final undoable operator consumes its prepared result exactly once."""
    return _ready.pop(token)


def cancel(key):
    global _state
    for token, task in list(_tasks.items()):
        if task['key'] == key:
            _tasks.pop(token)
            if hasattr(task['steps'], 'close'):
                task['steps'].close()
            if task['cancel']:
                task['cancel']()
            _state = None
            _redraw()


def clear():
    global _state
    for key in {task['key'] for task in _tasks.values()}:
        cancel(key)
    _ready.clear()
    _state = None
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)


def start(steps, *, key, name, validate, commit, on_error=None, on_cancel=None, context=None):
    """Prepare without an Undo step; commit(token) must invoke an UNDO operator."""
    cancel(key)
    token = uuid.uuid4().hex
    _tasks[token] = dict(steps=steps, key=key, name=name, validate=validate,
                         commit=commit, error=on_error, cancel=on_cancel, context=context)
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=.01)
    return token


def _tick():
    global _state
    if not _tasks:
        if _state and time.monotonic() <= _state['until']:
            return .1
        _state = None
        _redraw()
        return None
    token, task = next(iter(_tasks.items()))
    try:
        with bpy.context.temp_override(**task['context']) if task['context'] else nullcontext():
            _advance(token, task)
    except Exception as exc:
        _tasks.pop(token, None)
        _ready.pop(token, None)
        if hasattr(task['steps'], 'close'):
            task['steps'].close()
        _status(task, min(99, task.get('percent', 0)), '未完成',
                active=False, message=str(exc))
        if task['error']:
            task['error'](exc)
        else:
            from . import log
            log.logger().exception('Body preparation failed')
    return .001 if _tasks else .1


def _advance(token, task):
    # The validator also guards selection edits, undo and removed IDs.
    task['validate'](False)
    started = time.perf_counter()
    while True:
        try:
            step = next(task['steps'])
        except StopIteration as done:
            task['validate'](True)
            _ready[token] = done.value
            _status(task, 99, '提交模型')
            task['commit'](token)
            _ready.pop(token, None)
            _tasks.pop(token, None)
            _status(task, 100, '完成', active=False)
            break
        _status(task, min(98, step['percent']), step['stage'])
        # Each geometry/atlas chunk has a bounded work budget. Return to
        # Blender between chunks so navigation, cancellation and HUD work.
        if time.perf_counter() - started >= .012:
            break
