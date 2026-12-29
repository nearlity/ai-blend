"""Small durable preparation failures, separate from read-only verification."""
import hashlib
import json
import os
from pathlib import Path
import stat
import time
import uuid

MAX_BYTES = 16384


def _path(backend, root, catalog, directory):
    identity = [backend, os.path.normcase(os.path.abspath(os.path.expanduser(str(root)))), catalog]
    key = hashlib.sha256(json.dumps(identity).encode('utf-8')).hexdigest()
    if directory is None:
        from .runtime.data_paths import subdirectory
        directory = subdirectory('prepare-diagnostics', create=False)
    path = Path(directory) / (key + '.json')
    for parent in (path, *path.parents):
        try:
            info = parent.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise OSError('诊断目录不能包含链接')
    return path


def read(backend, root, catalog, directory=None):
    try:
        path = _path(backend, root, catalog, directory)
        if path.stat().st_size > MAX_BYTES:
            return None
        with path.open('rb') as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return None
        result = json.loads(raw)
        if (not isinstance(result, dict) or result.get('schema_version') != 1
                or not isinstance(result.get('reason'), str)):
            return None
        return result
    except (OSError, ValueError):
        return None


def record(job, directory=None):
    """Only real terminal preparation changes the retained failure."""
    if (job.get('operation') not in {'prepare_runtime', 'prepare_background'}
            or job.get('verify_only', True) or not job.get('catalog_sha256')
            or job.get('status') not in {'FAILED', 'CANCELLED', 'SUCCEEDED'}):
        return
    path = _path(job['backend'], job['runtime_root'], job['catalog_sha256'], directory)
    if job['status'] == 'SUCCEEDED':
        path.unlink(missing_ok=True)
        return
    reason = str(job.get('technical_detail') or job.get('detail') or '准备失败')[:2048]
    result = dict(schema_version=1, code=job.get('error_code') or job['status'],
                  reason=' '.join(reason.split()), job_id=job['job_id'], timestamp=time.time())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
