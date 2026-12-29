"""Conservative task-cache filesystem operations; no Blender or model imports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import time
import uuid

TERMINAL = frozenset({'SUCCEEDED', 'FAILED', 'STALE', 'CANCELLED'})
DAY = 86400
MAX_BYTES = 10 * 1024 ** 3
TRASH = '.isb-task-trash'
MAX_RECORD = 1024 * 1024


def task_id(value):
    if not isinstance(value, str):
        return None
    try:
        result = str(uuid.UUID(value))
        return result if result == value.lower() and len(value) == 36 else None
    except ValueError:
        return None


def reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 0x400)


def safe_path(root, path):
    """Validate lexical containment and every existing ancestor without following links."""
    root, path = Path(os.path.abspath(root)), Path(os.path.abspath(path))
    if not path.is_relative_to(root):
        raise ValueError('Task path escaped cache root')
    for current in reversed((path, *path.parents)):
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        if reparse(info):
            raise ValueError('Task path contains a link or reparse point')
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError('Task root is not a directory')
    return path


def _record(path):
    info = path.lstat()
    if reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RECORD:
        raise ValueError('Invalid task record')
    value = json.loads(path.read_text(encoding='utf8'))
    if not isinstance(value, dict):
        raise ValueError('Invalid task record')
    return value


def tree_info(root, directory):
    """Yield between every directory entry; never descend into reparse points."""
    directory = safe_path(root, directory)
    stack, size, newest, files = [directory], 0, 0., 0
    while stack:
        current = stack.pop()
        info = current.lstat()
        if reparse(info):
            raise ValueError('Linked task member')
        newest = max(newest, info.st_mtime)
        if stat.S_ISDIR(info.st_mode):
            with os.scandir(current) as entries:
                for entry in entries:
                    stack.append(Path(entry.path))
                    yield None
        elif stat.S_ISREG(info.st_mode):
            size += info.st_size
            files += 1
        else:
            raise ValueError('Unsupported task member')
        yield None
    return {'bytes': size, 'mtime': newest, 'files': files}


def inspect_task(root, directory):
    directory = safe_path(root, directory)
    identifier = task_id(directory.name)
    if directory.parent != Path(os.path.abspath(root)) or not identifier:
        raise ValueError('Not a direct UUID task directory')
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError('Task is not a directory')
    record_path = directory / 'job.json'
    try:
        record = _record(record_path)
    except FileNotFoundError:
        record = None
    except (ValueError, UnicodeError, TypeError):
        record = {'invalid': True}
    eligible = record is None or (record.get('job_id') == identifier and record.get('status') in TERMINAL)
    if record and record.get('operation') in {'generate', 'asset_appearance','asset_structure','asset_refine'} and record.get('result_validated'):
        eligible = False
    measured = yield from tree_info(root, directory)
    return dict(measured, id=identifier, path=str(directory), missing=record is None,
                inode=(info.st_dev, info.st_ino), directory_mtime=info.st_mtime,
                record=record, eligible=eligible)


def inventory(root):
    """Incremental scan. Unsafe/active directories are never eligible, even under pressure."""
    root = safe_path(root, root)
    items, total = [], 0
    with os.scandir(root) as entries:
        for entry in entries:
            yield None
            if not task_id(entry.name):
                continue
            try:
                item = yield from inspect_task(root, Path(entry.path))
                items.append(item)
                total += item['bytes']
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
    return items, total


def candidates(items, total, protected=(), *, now=None, max_bytes=MAX_BYTES):
    now = time.time() if now is None else now
    protected = set(protected)
    chosen = []
    for item in sorted(items, key=lambda item: (item['mtime'], item['id'])):
        age = now - item['mtime']
        if not item.get('eligible', False) or item['id'] in protected or age <= DAY:
            continue
        if item['missing'] or age > 7 * DAY or total > max_bytes:
            chosen.append(item)
            total -= item['bytes']
    return chosen


def cleanup_plan(items, total, *, now=None, max_bytes=MAX_BYTES):
    """Send actual successfully removed bytes back; skipped/protected items free nothing."""
    for item in sorted(items, key=lambda item: (item['mtime'], item['id'])):
        if candidates([item], total, now=now, max_bytes=max_bytes):
            removed = yield item
            total -= max(0, min(int(removed or 0), item['bytes']))


def quarantine(root, item, protected=()):
    """Called only after the host rechecks current references; one atomic rename."""
    if not item.get('eligible', False) or item['id'] in set(protected):
        return None
    root = safe_path(root, root)
    source = safe_path(root, item['path'])
    if source.parent != root or task_id(source.name) != item['id']:
        raise ValueError('Invalid task candidate')
    info = source.lstat()
    if (info.st_dev, info.st_ino) != tuple(item['inode']) or info.st_mtime != item['directory_mtime']:
        return None
    try:
        record = _record(source / 'job.json')
    except FileNotFoundError:
        record = None
    if record != item['record']:
        return None
    trash = safe_path(root, root / TRASH)
    trash.mkdir(exist_ok=True)
    container = trash / item['id']
    # Exclusive ownership: an earlier partial deletion is retried, never overwritten.
    try:
        container.mkdir()
    except FileExistsError:
        return None
    journal = container / 'entry.json'
    try:
        journal.write_text(json.dumps({'schema': 1, 'job_id': item['id'], 'bytes': item['bytes'],
            'snapshot': {key:item[key] for key in ('bytes','mtime','files')},
            'deleting':False, 'deleted_any':False}), encoding='utf8')
        os.rename(source, container / 'task')
        return container
    except OSError:
        # Only files made by this call, at checked absolute paths.
        try:
            journal.unlink()
            container.rmdir()
        except OSError:
            pass
        return None


def recycled(root):
    root = safe_path(root, root)
    trash = safe_path(root, root / TRASH)
    if not trash.exists():
        return []
    result = []
    with os.scandir(trash) as entries:
        for entry in entries:
            if not task_id(entry.name):
                continue
            path = Path(entry.path)
            try:
                safe_path(root, path)
                record = _record(path / 'entry.json')
                if record.get('schema') == 1 and record.get('job_id') == entry.name:
                    result.append(path)
            except (OSError, ValueError, TypeError):
                continue
    return result


def remove_recycled(root, container, guard=lambda: True):
    """Incremental unlink/rmdir of an owned quarantine. Locked trees remain retryable."""
    root, container = safe_path(root, root), safe_path(root, container)
    identifier = task_id(container.name)
    if container.parent != root / TRASH or not identifier:
        raise ValueError('Invalid recycle entry')
    record = _record(container / 'entry.json')
    if record.get('schema') != 1 or record.get('job_id') != identifier:
        raise ValueError('Unowned recycle entry')
    target = container / 'task'
    journal = container / 'entry.json'
    # Older partial journals have only deleting=True. Treat them conservatively
    # as already destructive; never restore a possibly incomplete task tree.
    deleted_any = bool(record.get('deleted_any', record.get('deleting', False)))

    def restore_untouched():
        original = safe_path(root, root / identifier)
        if not original.exists() and target.exists():
            os.rename(target, original)
            journal.unlink()
            container.rmdir()

    def check_guard():
        if guard():
            return
        if not deleted_any:
            restore_untouched()
        elif not journal.exists():
            # If the revision changed after removing the finished journal but
            # before rmdir, retain a valid retry record rather than an orphan.
            safe_path(root, journal).write_text(json.dumps(record), encoding='utf8')
        raise ValueError('References changed; retained task cache')

    def before_delete():
        check_guard()
        if not record.get('deleted_any'):
            # Persist before the first destructive syscall for crash safety.
            # A second guard runs after this I/O, immediately before deletion.
            record['deleted_any'] = True
            safe_path(root, journal).write_text(json.dumps(record), encoding='utf8')
        check_guard()

    if target.exists():
        # Check the whole tree before the first unlink; links cause a conservative skip.
        measured = yield from tree_info(root, target)
        if not deleted_any:
            if measured != record.get('snapshot') or not guard():
                # A file can be rewritten without changing the task directory's
                # mtime. Restore the untouched tree instead of deleting new work.
                restore_untouched()
                raise ValueError('Task changed during cleanup; retained')
            record['deleting'] = True
            (container / 'entry.json').write_text(json.dumps(record), encoding='utf8')
        check_guard()
        stack = [(target, False)]
        while stack:
            path, expanded = stack.pop()
            safe_path(root, path)
            info = path.lstat()
            if reparse(info):
                raise ValueError('Linked recycle member')
            if stat.S_ISDIR(info.st_mode):
                if expanded:
                    before_delete()
                    path.rmdir()
                    deleted_any = True
                else:
                    stack.append((path, True))
                    with os.scandir(path) as entries:
                        for entry in entries:
                            stack.append((Path(entry.path), False))
                            yield None
            elif stat.S_ISREG(info.st_mode):
                before_delete()
                path.unlink()
                deleted_any = True
            else:
                raise ValueError('Unsupported recycle member')
            yield None
    safe_path(root, journal)
    check_guard()
    journal.unlink()
    check_guard()
    container.rmdir()
    return int(record.get('bytes', 0))


def consume(iterator):
    """Drive filesystem generators on a worker/test thread, returning their result."""
    while True:
        try:
            next(iterator)
        except StopIteration as result:
            return result.value
