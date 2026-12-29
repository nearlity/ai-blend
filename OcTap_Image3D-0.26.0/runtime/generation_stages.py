"""Four fixed artifact stages; attempts reuse verified upstream files only."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import stat
import time
import uuid

STAGES = ('shape', 'mesh_uv', 'appearance', 'validate')
LIMIT = 1024 * 1024


def _safe(path):
    path = Path(path).absolute()
    for part in (path, *path.parents):
        try:
            value = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(value.st_mode) or getattr(value, 'st_file_attributes', 0) & 0x400:
            raise ValueError('阶段路径不能包含链接')
    return path


def _id(value):
    if not isinstance(value, str) or str(uuid.UUID(value)) != value:
        raise ValueError('阶段任务身份无效')
    return value


def _read(path):
    path = _safe(path)
    if not path.is_file() or not 0 < path.stat().st_size <= LIMIT:
        raise ValueError('阶段 manifest 大小无效')
    with path.open('rb') as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError('阶段 manifest 超出预算')
    return raw


def _hash(path):
    return hashlib.sha256(_read(path)).hexdigest()


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def journal_path(root, job_id):
    return _safe(Path(root) / _id(job_id) / 'pipeline.json')


def _save(path, record):
    raw = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    if len(raw) > LIMIT:
        raise ValueError('阶段记录超出预算')
    temporary = path.with_name('pipeline.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load(root, job_id):
    path = journal_path(root, job_id)
    result = json.loads(_read(path))
    if (not isinstance(result, dict) or result.get('schema_version') != 1
            or result.get('job_id') != job_id or set(result.get('stages', {})) != set(STAGES)):
        raise ValueError('阶段记录格式无效')
    return result


def output_path(root, descriptor):
    name = descriptor.get('path') if isinstance(descriptor, dict) else None
    if (not isinstance(name, str) or ':' in name or '\\' in name
            or any(part in {'', '.', '..'} for part in name.split('/'))):
        raise ValueError('阶段结果路径无效')
    _id(name.split('/')[0])
    path = _safe(Path(root) / name)
    if _hash(path) != descriptor.get('sha256'):
        raise ValueError('阶段结果摘要改变')
    return path


def importable(record):
    return all(record.get('stages', {}).get(stage, {}).get('state') == 'SUCCEEDED' for stage in STAGES)


def run(root, job_id, callbacks, *, resume=None, settings=None, cancel=lambda: False,
        progress=lambda stage, detail: None, boundary=lambda name, stage: None):
    root = _safe(root)
    path = journal_path(root, job_id)
    if path.exists():
        raise ValueError('新尝试必须使用新的 job_id')
    if set(callbacks) != set(STAGES):
        raise ValueError('必须提供固定的四个阶段')
    settings = settings or {}
    if set(settings) - set(STAGES):
        raise ValueError('未知阶段参数')
    previous = load(root, resume) if resume else None
    record = dict(schema_version=1, job_id=job_id, parent_job_id=resume,
        stages={name: dict(state='PENDING', settings_hash=_json_hash(settings.get(name, {}))) for name in STAGES},
        import_={'state': 'PENDING'})
    record['import'] = record.pop('import_')
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(path, record)
    upstream = None
    reuse = previous is not None
    for stage in STAGES:
        entry = record['stages'][stage]
        try:
            if cancel():
                raise InterruptedError('阶段已取消')
            old = previous['stages'][stage] if previous else {}
            reuse = (reuse and old.get('state') == 'SUCCEEDED'
                     and old.get('settings_hash') == entry['settings_hash']
                     and old.get('input') == upstream)
            if reuse:
                output_path(root, old['output'])
                entry.update(deepcopy(old), reused_from_job=resume)
                upstream = entry['output']
                _save(path, record)
                continue
            entry.update(state='RUNNING', input=upstream, started_at=time.time())
            _save(path, record)
            progress(stage, {'state': 'RUNNING'})
            directory = path.parent / 'output' / stage
            directory.mkdir(parents=True, exist_ok=False)
            result = _safe(callbacks[stage](output_path(root, upstream) if upstream else None, directory))
            if not result.is_relative_to(path.parent) and (not upstream or result != output_path(root, upstream)):
                raise ValueError('阶段结果越出本次任务或直接上游')
            raw = _read(result)
            digest = hashlib.sha256(raw).hexdigest()
            manifest = json.loads(raw)
            descriptor = dict(path=result.relative_to(root).as_posix(), sha256=digest,
                              revision_id=manifest.get('revision_id'), digests=manifest.get('digests'))
            boundary('before_commit', stage)
            if cancel():
                raise InterruptedError('阶段已取消')
            entry.update(state='SUCCEEDED', output=descriptor, finished_at=time.time())
            _save(path, record)
            boundary('after_commit', stage)
            upstream = descriptor
            progress(stage, {'state': 'SUCCEEDED'})
        except Exception as exc:
            entry.update(state='CANCELLED' if cancel() or isinstance(exc, InterruptedError) else 'FAILED',
                         reason=str(exc)[:2048], finished_at=time.time())
            _save(path, record)
            raise
    return output_path(root, upstream)
