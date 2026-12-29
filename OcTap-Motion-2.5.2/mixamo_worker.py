"""Receive completed local downloads and open Mixamo in the default browser.
Run: python mixamo_worker.py --command watch --job /path/to/job.json
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import re
import sys
import time
import uuid
import webbrowser

try:
    from .storage import data_root, atomic_json, read_json, file_hash
    from .asset_library import enqueue
    from .runtime import require_network
except ImportError:
    from storage import data_root, atomic_json, read_json, file_hash
    from asset_library import enqueue
    from runtime import require_network

HOME_URL = 'https://www.mixamo.com/'
COMMANDS = ('open', 'watch')


class BridgeError(RuntimeError):
    def __init__(self, message, state='error'):
        super().__init__(message)
        self.state = state


def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == 'nt':
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if handle:
            kernel.CloseHandle(ctypes.c_void_p(handle))
            return True
        return kernel.GetLastError() == 5  # inaccessible process is not stale
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def profile_lock(root, filename='download-watch.lock'):
    """One watcher per folder; recover locks only from known-dead workers."""
    path = Path(root) / filename
    token = uuid.uuid4().hex
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump({'pid': os.getpid(), 'token': token}, stream)
            break
        except FileExistsError:
            owner = read_json(path, {})
            if attempt == 0 and owner.get('pid') and not _pid_alive(owner['pid']):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                continue
            raise BridgeError('该目录正在接收下载', 'busy')
    try:
        yield
    finally:
        if read_json(path, {}).get('token') == token:
            path.unlink(missing_ok=True)


def _cancelled(job_dir):
    return any((Path(job_dir) / name).exists() for name in ('cancel', 'cancel.flag', 'cancel.json'))


def _check_cancel(job_dir):
    if _cancelled(job_dir):
        raise BridgeError('已取消', 'cancelled')


def _progress(job_dir, stage, message, state='running', **extra):
    atomic_json(Path(job_dir) / 'progress.json', {'state': state, 'stage': stage, 'message': message, **extra})


def _timeout(payload, default):
    return max(1.0, min(float(payload.get('timeout_seconds', default)), 600.0))


def open_official_site():
    """Normal default-browser login; no automation or session inspection."""
    opened = webbrowser.open(HOME_URL, new=2)
    return {
        'ok': bool(opened), 'state': 'browser_opened' if opened else 'unavailable',
        'message': '已打开 Mixamo；请在浏览器登录和下载' if opened else '无法打开浏览器，请手动访问 mixamo.com',
        'url': HOME_URL, 'login_status': 'unverified', 'mode': 'normal_browser',
    }


def _unfinished_download(path):
    suffixes = ('.crdownload', '.part', '.partial', '.download', '.tmp')
    return any(Path(str(path) + suffix).exists() or path.with_suffix(suffix).exists() for suffix in suffixes)


def watch_downloads(payload, job_dir):
    """Watch one chosen directory. Continuous jobs publish bounded change events.

    This is a local operation and never needs account/network access. Stable files
    pass signature/copy validation; Blender separately verifies animation on import.
    """
    if not payload.get('folder'):
        raise BridgeError('请先选择浏览器下载目录')
    folder = Path(payload['folder']).expanduser().resolve()
    if not folder.is_dir():
        raise BridgeError('选择的下载目录不存在')
    identity = hashlib.sha256(os.path.normcase(str(folder)).encode('utf-8')).hexdigest()
    state_root = data_root() / 'watchers'
    state_root.mkdir(parents=True, exist_ok=True)
    with profile_lock(state_root, identity + '.lock'):
        return _watch_downloads(payload, Path(job_dir), folder, state_root / (identity + '.json'))


def _watch_downloads(payload, job_dir, folder, state_path):
    stable_seconds = max(0.2, min(float(payload.get('stable_seconds', 3)), 30))
    continuous = payload.get('continuous', False) is True
    include_existing = bool(payload.get('include_existing', not continuous))
    baseline = {}
    for path in folder.iterdir():
        try:
            # A file still accompanied by .crdownload/.part is not an old complete
            # file. Its final rename/removal must be detected even if size is stable.
            if path.is_file() and not _unfinished_download(path):
                stat = path.stat()
                baseline[str(path.resolve())] = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            pass
    observed, processed, imported, errors = {}, {}, {}, {}
    history = read_json(state_path, {}) or {}
    completed = history.get('completed', {}) if isinstance(history.get('completed'), dict) else {}
    revision, ignored = 0, 0
    deadline = (float('inf') if continuous and 'timeout_seconds' not in payload
                else time.monotonic() + _timeout(payload, 180))
    _progress(job_dir, 'watch', '正在监听新下载；可继续生成动作或渲染', mode='normal_browser', login_status='unverified')
    while time.monotonic() < deadline:
        if payload.get('parent_pid') and not _pid_alive(payload['parent_pid']):
            return {'ok': False, 'state': 'cancelled', 'message': 'Blender 已退出，下载监听已停止',
                    'assets': list(imported.values()), 'errors': list(errors.values()), 'folder': str(folder)}
        if _cancelled(job_dir):
            return {'ok': False, 'state': 'cancelled', 'message': '已停止检测下载',
                    'assets': list(imported.values()), 'errors': list(errors.values()),
                    'folder': str(folder), 'ignored_duplicates': ignored}
        now = time.monotonic()
        try:
            candidates = list(folder.iterdir())
        except OSError as exc:
            raise BridgeError('无法读取所选下载目录') from exc
        for path in candidates:
            if path.suffix.lower() not in {'.fbx', '.bvh', '.glb'} or not path.is_file():
                continue
            key = str(path.resolve())
            stamp = None
            try:
                stat = path.stat()
                stamp = (stat.st_size, stat.st_mtime_ns)
                if not include_existing and baseline.get(key) == stamp:
                    continue
                if stat.st_size == 0 or _unfinished_download(path):
                    observed.pop(key, None)
                    continue
                if processed.get(key) == stamp:
                    continue
                previous = observed.get(key)
                if previous is None or previous[0] != stamp:
                    observed[key] = (stamp, now)
                    continue
                if now - previous[1] < stable_seconds or time.time() - stat.st_mtime < stable_seconds:
                    continue
                digest = file_hash(path)
                metadata = {
                    'source': 'mixamo', 'title': path.stem, 'require_mixamo': True,
                    'parameters': 'unknown',
                    'browser_import': {'intended_site': 'mixamo', 'source_confirmed': False,
                                       'login_status': 'unverified', 'stable_seconds': stable_seconds},
                }
                try:
                    from .rig_assistant import download_metadata
                except ImportError:
                    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
                    from octap_motion2imgvid.rig_assistant import download_metadata
                metadata.update(download_metadata(path, folder))
                for field in ('thumbnail_character','character_thumbnail','thumbnail_registry_path'):
                    if payload.get(field) is not None:metadata[field]=payload[field]
                item = enqueue(path, metadata, root=payload.get('library_root'))
                if item.get('status') in ('complete', 'completed', 'skipped') or item['id'] in imported:
                    processed[key] = stamp
                    completed[key] = {'stamp': list(stamp), 'sha256': digest}
                    ignored += 1
                    atomic_json(state_path, {'version': 1, 'folder': str(folder),
                                            'completed': dict(list(completed.items())[-10000:])})
                    continue
                # Record the observed source, never infer an online animation ID,
                # frame rate, or character identity from the filename.
                imported[item['id']] = item
                processed[key] = stamp
                completed[key] = {'stamp': list(stamp), 'sha256': item['id']}
                atomic_json(state_path, {'version': 1, 'folder': str(folder),
                                        'completed': dict(list(completed.items())[-10000:])})
                errors.pop(key, None)
                revision += 1
                # One latest revision is sufficient: Blender refreshes the library
                # snapshot, so a slow poll cannot lose an earlier completed asset.
                message = f'接收中 · 待处理 {len(imported)} 个文件'
                atomic_json(job_dir / 'events.json', {'revision': revision,
                    'kind': 'library_queue_changed', 'last_asset_id': item['id'],
                    'added': len(imported), 'message': message})
                _progress(job_dir, 'watch', message, mode='normal_browser', login_status='unverified')
            except (OSError, ValueError) as exc:
                # A changed file is tried again after another stable interval.
                processed[key] = stamp
                errors[key] = {'path': key, 'message': str(exc)}
        if imported and payload.get('stop_after_first', not continuous):
            return {'ok': True, 'state': 'completed', 'message': '下载文件已进入处理队列',
                    'assets': list(imported.values()), 'errors': list(errors.values()), 'folder': str(folder),
                    'mode': 'normal_browser', 'login_status': 'unverified'}
        time.sleep(0.2)
    return {'ok': bool(imported), 'state': 'completed' if imported else 'timeout',
            'message': '检测结束，文件已进入处理队列' if imported else '等待下载超时；可下载后重新检测或直接导入文件',
            'assets': list(imported.values()), 'errors': list(errors.values()), 'folder': str(folder),
            'ignored_duplicates': ignored,
            'mode': 'normal_browser', 'login_status': 'unverified'}


def run(command, payload, job_dir):
    _check_cancel(job_dir)
    if command == 'watch':
        return watch_downloads(payload, job_dir)
    if command == 'open':
        try:
            require_network(payload.get('network_allowed', False))
        except PermissionError as exc:
            raise BridgeError(str(exc), 'network_disabled') from exc
        return open_official_site()
    raise BridgeError('不支持的 Mixamo 操作')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--command', choices=COMMANDS, required=True)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args(argv)
    job_file = args.job.resolve()
    job_dir = job_file.parent
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        with job_file.open('r', encoding='utf-8-sig') as stream:
            payload = json.load(stream)
        if not isinstance(payload, dict):
            raise BridgeError('任务内容必须是 JSON 对象')
        try:
            from .version_guard import validate, VersionMismatch
        except ImportError:
            from version_guard import validate, VersionMismatch
        try:
            validate(payload)
        except VersionMismatch as exc:
            raise BridgeError(str(exc), 'failed') from exc
        result = run(args.command, payload, job_dir)
    except BridgeError as exc:
        result = {'ok': False, 'state': exc.state, 'message': str(exc)}
    except Exception as exc:
        # Do not persist web page HTML, cookies, URLs carrying account data, or stack traces.
        result = {'ok': False, 'state': 'error', 'message': 'Mixamo 任务未完成：' + type(exc).__name__}
    result['command'] = args.command
    atomic_json(job_dir / 'result.json', result)
    _progress(job_dir, args.command, result.get('message', ''), state=result.get('state', 'error'))
    print(json.dumps({'state': result['state'], 'ok': result['ok'], 'message': result.get('message', '')}, ensure_ascii=True))
    return 0 if result.get('ok') else 2


if __name__ == '__main__':
    sys.exit(main())
