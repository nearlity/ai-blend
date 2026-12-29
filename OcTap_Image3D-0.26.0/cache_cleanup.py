"""Background task-cache I/O with incremental main-thread Blender reference guards."""
import os
from pathlib import Path
import queue
import threading
import time

import bpy
from bpy.app.handlers import persistent

from . import ai_jobs, log, task_cache

_runner = None
_revision = 0
_last = {'running': False, 'deleted': 0, 'bytes': 0, 'skipped': 0, 'max_tick_seconds': 0., 'error': ''}


def path_task_id(root, value):
    if not isinstance(value, str) or not value:
        return None
    identifier = task_cache.task_id(value)
    if identifier:
        return identifier
    try:
        path = Path(os.path.abspath(value))
        relative = path.relative_to(root)
        if len(relative.parts) > 1 and relative.parts[0] == task_cache.TRASH:
            return task_cache.task_id(relative.parts[1])
        return task_cache.task_id(relative.parts[0]) if relative.parts else None
    except (ValueError, OSError):
        return None


def _datablocks():
    # BlendData's COLLECTION properties cover all ID kinds, including unused IDs.
    for prop in bpy.data.bl_rna.properties:
        if prop.type == 'COLLECTION':
            for block in getattr(bpy.data, prop.identifier):
                yield block


def reference_ids(root):
    """Yield for every property/element; any incomplete scan fails closed."""
    protected, seen, held = set(), set(), []
    count = 0
    for block in _datablocks():
        yield None
        stack = [(block, 0)]
        while stack:
            value, depth = stack.pop()
            count += 1
            if count > 1000000 or depth > 32:
                raise ValueError('任务引用过多，已跳过清理')
            if isinstance(value, str):
                identifier = path_task_id(root, value)
                if identifier:
                    protected.add(identifier)
                if value.startswith('//'):
                    identifier = path_task_id(root, bpy.path.abspath(value, library=getattr(block, 'library', None)))
                    if identifier:
                        protected.add(identifier)
            elif hasattr(value, 'keys'):
                pointer = ('RNA', value.as_pointer()) if hasattr(value, 'as_pointer') else ('PY', id(value))
                if pointer not in seen:
                    seen.add(pointer)
                    held.append(value)  # Prevent transient IDPropertyGroup wrapper id reuse.
                    for key in value.keys():
                        stack.append((value[key], depth + 1))
                        yield None
            elif isinstance(value, (list, tuple)) or type(value).__name__ == 'IDPropertyArray':
                for member in value:
                    stack.append((member, depth + 1))
                    yield None
            yield None
        for attribute in ('filepath', 'filepath_raw'):
            value = getattr(block, attribute, '')
            if value:
                identifier = path_task_id(root, bpy.path.abspath(value, library=getattr(block, 'library', None)))
                if identifier:
                    protected.add(identifier)
            yield None
        state = getattr(block, 'isb', None)
        if state is not None:
            for attribute in ('depth_manifest', 'background_manifest', 'source_path', 'original_path'):
                value = getattr(state, attribute, '')
                if value:
                    identifier = path_task_id(root, bpy.path.abspath(value, library=getattr(block, 'library', None)))
                    if identifier:
                        protected.add(identifier)
                yield None
    protected.update(ai_jobs.SESSION_TASK_IDS)
    protected.update(job.get('job_id') for job in ai_jobs.JOBS)
    protected.update(job.get('auto_request', {}).get('gen_background_job') for job in ai_jobs.JOBS)
    return protected


class _Run:
    def __init__(self, root):
        self.root = root
        self.pending = queue.Queue()
        self.answers = queue.Queue()
        self.stop = threading.Event()
        self.done = threading.Event()
        self.scan = self.item = None
        self.scan_revision = 0
        self.result = dict(_last, running=True, deleted=0, bytes=0, skipped=0, max_tick_seconds=0., error='')
        self.thread = threading.Thread(target=self.work, name='ISB task cleanup', daemon=True)
        self.thread.start()

    def consume(self, generator):
        while not self.stop.is_set():
            try:
                next(generator)
            except StopIteration as result:
                return result.value
        raise InterruptedError('Cleanup stopped')

    def remove(self, container, approval):
        try:
            removed = self.consume(task_cache.remove_recycled(self.root, container,
                guard=lambda: not self.stop.is_set() and _revision == approval['revision']))
            self.result['deleted'] += 1
            self.result['bytes'] += removed
        except (OSError, ValueError):
            self.result['skipped'] += 1

    def work(self):
        try:
            # A saved project may have acquired references since the last run.
            # Even owned partial deletions pass the same current reference guard.
            for container in task_cache.recycled(self.root):
                self.pending.put({'id':container.name, 'path':str(container), 'recycle':True})
                approved = self.answer()
                if approved is not None and _revision == approved['revision']:
                    self.remove(container, approved)
                else:
                    self.result['skipped'] += 1
            items, total = self.consume(task_cache.inventory(self.root))
            plan = task_cache.cleanup_plan(items, total)
            removed = None
            while True:
                try:
                    item = plan.send(removed)
                except StopIteration:
                    break
                removed = 0
                if self.stop.is_set():
                    break
                try:
                    current = self.consume(task_cache.inspect_task(self.root, item['path']))
                    if current != item:
                        self.result['skipped'] += 1
                        continue
                except (OSError, ValueError):
                    self.result['skipped'] += 1
                    continue
                self.pending.put(item)
                approved = self.answer()
                if approved is None or _revision != approved['revision']:
                    self.result['skipped'] += 1
                else:
                    container = task_cache.quarantine(self.root, item, approved['protected'])
                    if container is None:
                        self.result['skipped'] += 1
                    else:
                        before = self.result['bytes']
                        self.remove(container, approved)
                        removed = self.result['bytes'] - before
        except InterruptedError:
            pass
        except Exception as exc:
            self.result['error'] = str(exc)
        finally:
            self.done.set()

    def answer(self):
        while not self.stop.is_set():
            try:
                return self.answers.get(timeout=.1)
            except queue.Empty:
                pass
        raise InterruptedError('Cleanup stopped')


def status():
    return dict(_runner.result if _runner is not None else _last)


def request_cleanup():
    global _runner
    if _runner is not None:
        return False
    try:
        # Preserve the lexical path: jobs_root() resolves aliases, which would
        # hide an unsafe junction in the configured base before our inspection.
        from .runtime.data_paths import subdirectory
        root = subdirectory('tasks', create=False)
        _runner = _Run(root)
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=.01, persistent=True)
        return True
    except (OSError, ValueError) as exc:
        _last['error'] = str(exc)
        log.logger().warning('Task cache cleanup skipped: %s', exc)
        return False


def tick():
    global _runner, _last
    runner = _runner
    if runner is None:
        return None
    started = time.perf_counter()
    try:
        if runner.done.is_set():
            _last = dict(runner.result, running=False)
            log.logger().info('Task cache cleanup: deleted=%s bytes=%s skipped=%s error=%s',
                              _last['deleted'], _last['bytes'], _last['skipped'], _last['error'])
            _runner = None
            return None
        if runner.item is None:
            try:
                runner.item = runner.pending.get_nowait()
            except queue.Empty:
                return .02
        if runner.scan is None or runner.scan_revision != _revision:
            runner.scan, runner.scan_revision = reference_ids(runner.root), _revision
        while time.perf_counter() - started < .02:
            try:
                next(runner.scan)
            except StopIteration as completed:
                protected = completed.value
                # No filesystem operation runs on Blender's timer. The worker
                # checks this revision before rename and again before unlink.
                protected.update(ai_jobs.SESSION_TASK_IDS)
                protected.update(job.get('job_id') for job in ai_jobs.JOBS)
                approval = None if runner.item['id'] in protected else {'revision':_revision,'protected':protected}
                runner.answers.put(approval)
                runner.scan = runner.item = None
                break
    except Exception as exc:
        runner.result['error'] = str(exc)
        runner.stop.set()
    finally:
        runner.result['max_tick_seconds'] = max(runner.result['max_tick_seconds'], time.perf_counter() - started)
    return .02


@persistent
def references_changed(*_args):
    global _revision
    _revision += 1


def _start():
    request_cleanup()
    return None


def register():
    for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_pre,
                     bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if references_changed not in handlers:
            handlers.append(references_changed)
    if not bpy.app.timers.is_registered(_start):
        bpy.app.timers.register(_start, first_interval=.5)


def unregister():
    global _runner
    if _runner is not None:
        _runner.stop.set()
        _runner = None
    for callback in (_start, tick):
        if bpy.app.timers.is_registered(callback):
            bpy.app.timers.unregister(callback)
    for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_pre,
                     bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if references_changed in handlers:
            handlers.remove(references_changed)


class ISB_OT_clean_task_cache(bpy.types.Operator):
    bl_idname = 'isb.clean_task_cache'
    bl_label = '清理任务缓存'
    bl_description = '清理过期且未被工程引用的任务；保留当前会话和正在进行的任务'

    def execute(self, context):
        if request_cleanup():
            self.report({'INFO'}, '正在后台清理任务缓存')
        elif status()['running']:
            self.report({'INFO'}, '任务缓存正在清理')
        else:
            self.report({'WARNING'}, '任务缓存暂无法清理')
        return {'FINISHED'}


CLASSES = (ISB_OT_clean_task_cache,)
