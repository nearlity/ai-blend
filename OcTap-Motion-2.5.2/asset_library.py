"""Durable native Action assets. Pure filesystem code; no Blender imports.

The JSON index is a replaceable cache of per-asset records. Original downloads,
Motion v1 payloads and completed assets are immutable; failed jobs stay retryable.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid

try:
    from .storage import atomic_json, data_root, file_hash, read_json
except ImportError:
    from storage import atomic_json, data_root, file_hash, read_json

SCHEMA = 1
CATALOGS = {'mixamo': ('Mixamo', 'Mixamo'),
            'video': ('Generated/Video', '视频生成'),
            'pose': ('Generated/Pose', '姿势'),
            'custom': ('Custom', '我的动作'),
            'text': ('Custom', '我的动作'),
            'file': ('Custom', '我的动作')}
NAMESPACE = uuid.UUID('27ef3a43-66f8-55e4-94ae-8ec5114bf119')
_SHA = re.compile(r'^[0-9a-f]{64}$')
_motion_details_cache = {}
_index_cache = {}
_transaction_cache = {}
_recovery_cache = {}
_write_locks = threading.local()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _resolved(path):
    value = str(Path(path).resolve())
    if os.name == 'nt':
        if value.startswith('\\\\?\\UNC\\'):
            value = '\\\\' + value[8:]
        elif value.startswith('\\\\?\\'):
            value = value[4:]
    return Path(value)


def root(path=None):
    settings = (read_json(data_root() / 'settings.json', {}) or {}) if not path else {}
    configured = settings.get('library_path') or settings.get('asset_library_path')
    fallback = str(data_root() / 'assets')
    result = Path(path or os.environ.get('OCTAP_MOTION_LIBRARY') or configured or fallback).expanduser()
    if result.is_symlink():
        raise ValueError('动作库不能是符号链接')
    result.mkdir(parents=True, exist_ok=True)
    return _resolved(result)


def _inside(base, relative):
    # Windows may expand an 8.3 parent name once another worker creates it.
    # Resolve both sides at the same time instead of comparing a stale spelling.
    anchor = _resolved(base)
    value = _resolved(anchor / relative)
    if value == anchor or anchor not in value.parents:
        raise ValueError(f'动作库路径越界: {anchor!s} -> {value!s}')
    return value


def _prepare(base):
    for part in ('.octap/records', '.octap/sources', '.octap/motion', '.octap/staging', '.octap/transactions', '_trash'):
        _inside(base, part).mkdir(parents=True, exist_ok=True)


def native_root(base):
    """Only native assets are scanned by Blender in a manifest-based library."""
    base = _resolved(base)
    doc = read_json(base/'.octap/library.json', {}) or {}
    relative = (doc.get('layout') or {}).get('native_assets')
    if not relative:
        return base  # Existing libraries keep their exact paths.
    if not isinstance(relative, str) or Path(relative).is_absolute() or not _catalog_path(relative):
        raise ValueError('无效原生资产目录')
    return _inside(base, relative)


def _alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == 'nt':
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if handle:
            kernel.CloseHandle(ctypes.c_void_p(handle))
            return True
        return kernel.GetLastError() == 5
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def _lock(base, name='index', timeout=15):
    _prepare(base)
    path = _inside(base, '.octap/' + name + '.lock')
    token = uuid.uuid4().hex
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump({'pid': os.getpid(), 'token': token}, handle)
            break
        except FileExistsError:
            owner = read_json(path, {}) or {}
            if owner.get('pid') and not _alive(owner['pid']):
                path.unlink(missing_ok=True)
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError('动作库正在写入，请稍后重试')
            time.sleep(.05)
    try:
        key = str(_resolved(base))
        depths = getattr(_write_locks, 'depths', {})
        _write_locks.depths = depths
        depths[key] = depths.get(key, 0) + 1
        yield
    finally:
        depths[key] -= 1
        if not depths[key]:
            del depths[key]
        invalidate_index(base)
        if (read_json(path, {}) or {}).get('token') == token:
            path.unlink(missing_ok=True)


def catalog(kind):
    path, label = CATALOGS.get(kind, CATALOGS['file'])
    return {'id': str(uuid.uuid5(NAMESPACE, path)), 'path': path, 'label': label}


def ensure_motion_catalog(category, base):
    """Append a classifier catalog for new imports, preserving existing lines."""
    if not valid_category(category):
        raise ValueError('无效动作子分类')
    return ensure_resource_catalog(category, base)


def _catalog_path(value):
    parts = str(value).split('/')
    return (1 <= len(parts) <= 7 and len(str(value)) <= 512
            and all(part.strip() == part and part not in {'', '.', '..'}
                    and not any(c in part for c in ':\\\r\n\x00') for part in parts))


def save_catalogs(base):
    """Read native catalog hierarchy only when opening the save dialog."""
    path = native_root(base)/'blender_assets.cats.txt'
    rows = {}
    if path.is_file():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            parts = line.split(':', 2)
            if len(parts) != 3 or not _catalog_path(parts[1]):
                continue
            try:
                identity = str(uuid.UUID(parts[0]))
            except ValueError:
                continue
            rows.setdefault(parts[1], {'id':identity, 'path':parts[1], 'label':parts[2]})
    rows.setdefault('Custom', catalog('custom'))
    return sorted(rows.values(), key=lambda row:(row['path'] != 'Custom', row['path'].casefold()))


def resolve_save_catalog(category, base, *, create=False):
    """Keep existing user catalog UUIDs; new nested catalogs use stable IDs."""
    if not isinstance(category, str) or not _catalog_path(category):
        raise ValueError('分类名称无效，请用“/”分隔子分类')
    reserved = {'CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$'} | {
        prefix+str(index) for prefix in ('COM', 'LPT') for index in range(1, 10)}
    for part in category.split('/'):
        if (part.endswith(('.', ' ')) or part.split('.')[0].upper() in reserved
                or any(c in '<>"|?*' or ord(c) < 32 for c in part)):
            raise ValueError('分类不能使用系统保留名称、特殊字符或以句点结尾')
    for row in save_catalogs(base):
        if row['path'] == category:
            if create and category == 'Custom':
                ensure_catalogs(base)
            return row
    identity = (ensure_resource_catalog(category, base) if create else
                str(uuid.uuid5(NAMESPACE, category)))
    return {'id':identity, 'path':category, 'label':category.split('/')[-1]}


def ensure_resource_catalog(category, base, *, display_path=None):
    """Append a stable catalog UUID, keeping user-edited existing rows intact."""
    if not _catalog_path(category) or (display_path is not None and not _catalog_path(display_path)):
        raise ValueError('无效资产分类')
    identity = str(uuid.uuid5(NAMESPACE, category))
    path = native_root(base)/'blender_assets.cats.txt'
    with _lock(Path(base)):
        path.parent.mkdir(parents=True, exist_ok=True)
        old = path.read_text(encoding='utf-8') if path.exists() else '# OcTap Motion catalogs\nVERSION 1\n'
        if not any(line.startswith(identity+':') for line in old.splitlines()):
            with path.open('a' if path.exists() else 'w',encoding='utf-8',newline='\n') as stream:
                if not path.stat().st_size:stream.write(old)
                if old and not old.endswith('\n'):stream.write('\n')
                shown = display_path or category
                stream.write(identity+':'+shown+':'+shown.split('/')[-1]+'\n')
    return identity


def valid_category(category):
    value = str(category)
    parts = value.split('/')
    return (2 <= len(parts) <= 7 and len(value) <= 512 and parts[0] in {'Mixamo','File','Custom'}
            and all(part.strip() == part and part not in {'','.','..'}
                    and not any(c in part for c in ':\\\r\n\x00') for part in parts))


def ensure_catalogs(root=None):
    base = globals()['root'](root)
    with _lock(base):
        path = native_root(base) / 'blender_assets.cats.txt'
        path.parent.mkdir(parents=True, exist_ok=True)
        old = path.read_text(encoding='utf-8') if path.exists() else '# OcTap Motion catalogs\nVERSION 1\n'
        identifiers = {line.split(':', 1)[0].strip() for line in old.splitlines() if ':' in line and not line.lstrip().startswith('#')}
        missing = {catalog(kind)['id']: catalog(kind) for kind in CATALOGS if catalog(kind)['id'] not in identifiers}
        if missing:
            # Do not rewrite existing catalog names, nesting, comments or order.
            with path.open('a' if path.exists() else 'w', encoding='utf-8', newline='\n') as handle:
                if not path.stat().st_size:
                    handle.write(old)
                elif old and not old.endswith('\n'):
                    handle.write('\n')
                for item in missing.values():
                    handle.write(f"{item['id']}:{item['path']}:{item['label']}\n")
        return [catalog(k) for k in ('mixamo', 'video', 'pose', 'custom')]


def _stat(path):
    try:
        value = path.stat()
        return value.st_mtime_ns, value.st_ctime_ns, value.st_size, value.st_ino
    except OSError:
        return None


def invalidate_index(root=None):
    if root is None:
        _index_cache.clear()
        _transaction_cache.clear()
        _recovery_cache.clear()
    else:
        _index_cache.pop(str(_resolved(root)), None)


def _transactions(base):
    rows = []
    for path in sorted((base/'.octap/transactions').glob('*.json')):
        stamp = _stat(path)
        key = str(path)
        cached = _transaction_cache.get(key)
        if cached is None or cached[0] != stamp:
            cached = (stamp, read_json(path, {}) or {})
            _transaction_cache[key] = cached
        item = cached[1]
        try:
            destination = _inside(base, item['asset_path'])
            rows.append((path, stamp, item, destination, _stat(destination)))
        except (KeyError, ValueError):
            continue
    return rows


def index_token(base):
    """Metadata invalidation token; no native or Motion payloads are opened."""
    base = _resolved(base)
    index_stamp = _stat(base/'.octap/index.json')
    records = _stat(base/'.octap/records') if index_stamp is None else None
    transactions = tuple((str(p), stamp, dest_stamp) for p, stamp, _r, _d, dest_stamp in _transactions(base))
    return index_stamp, records, transactions


def _index(base, *, fresh=False):
    base = _resolved(base)
    key = str(base)
    fresh = fresh or bool(getattr(_write_locks, 'depths', {}).get(key))
    token = index_token(base)
    cached = _index_cache.get(key)
    if not fresh and cached is not None and cached[0] == token:
        return cached[1]
    doc = read_json(base / '.octap/index.json', None)
    if isinstance(doc, dict) and doc.get('version') == SCHEMA and isinstance(doc.get('assets'), dict):
        doc['assets'].update(_committed_transactions(base, doc['assets']))
    else:
        # Missing/corrupt index never means an empty library and does not overwrite it.
        doc = {'version': SCHEMA, 'assets': _scan_records(base), 'updated_at': _now()}
    if not fresh:
        _index_cache[key] = token, doc
    return doc


def _scan_records(base):
    records = {}
    for path in sorted((base / '.octap/records').glob('*.json')):
        record = read_json(path, {}) or {}
        if _SHA.fullmatch(str(record.get('id', ''))):
            try:
                _inside(base, record['asset_path'])
                records[record['id']] = record
            except (ValueError, KeyError):
                continue
    records.update(_committed_transactions(base))
    return records


def _committed_transactions(base, indexed=None):
    """Recover an atomic blend replacement interrupted before its index write."""
    records = {}
    for path, stamp, item, destination, destination_stamp in _transactions(base):
        if not _SHA.fullmatch(str(item.get('id', ''))):
            continue
        previous = (indexed or {}).get(item['id'])
        if (previous and previous.get('asset_path') == item.get('asset_path')
                and previous.get('blend_sha256') == item.get('blend_sha256')):
            continue  # Already committed: a historical journal is not a read-time audit.
        try:
            token = stamp, destination_stamp
            cached = _recovery_cache.get(str(path))
            if cached is None or cached[0] != token:
                cached = token, bool(destination_stamp is not None and destination.is_file()
                                     and file_hash(destination) == item['blend_sha256'])
                _recovery_cache[str(path)] = cached
            if cached[1]:
                records[item['id']] = item
        except (OSError, KeyError, ValueError):
            continue
    return records


def _public(record, base, verify=False):
    result = json.loads(json.dumps(record))
    metadata = result.get('metadata') or {}
    if metadata.get('reference_video_relative'):
        metadata['reference_video_path'] = str(_inside(base, metadata['reference_video_relative']))
    asset_path = _inside(base, result['asset_path'])
    result['cache_path'] = str(asset_path)
    result['source_path'] = str(_inside(base, result['source_file'])) if result.get('source_file') else ''
    result['available'] = asset_path.is_file()
    result['integrity'] = 'unchecked' if result['available'] else 'missing'
    if verify and result['available']:
        result['available'] = file_hash(asset_path) == result['blend_sha256']
        result['integrity'] = 'ok' if result['available'] else 'mismatch'
    result['blend_integrity'] = result['integrity']
    result['motion_integrity'] = 'unchecked'
    result['canonical_recoverable'] = False
    if result.get('motion_path'):
        result.setdefault('metadata', {})['motion_asset'] = str(_inside(base, result['motion_path']))
        if verify:
            directory = _inside(base, result['motion_path'])
            result['motion_integrity'] = 'ok'
            for filename, key in (('motion.json', 'motion_json_sha256'), ('motion.npz', 'motion_npz_sha256')):
                path = directory / filename
                if not path.is_file() or file_hash(path) != result.get(key):
                    result['available'], result['integrity'] = False, 'motion_mismatch'
                    result['motion_integrity'] = 'mismatch'
            # Queue repair still sees an incomplete asset. Interactive preview can
            # recover its canonical motion only from a SHA-verified native file.
            result['canonical_recoverable'] = (result['blend_integrity'] == 'ok'
                                               and result['motion_integrity'] == 'mismatch')
    if result.get('thumbnail'):
        result['thumbnail'] = str(_inside(base, result['thumbnail']))
    return result


def _motion_finger_state(directory):
    """Infer legacy hand coverage from its small JSON, never load animation NPZ."""
    path = Path(directory)/'motion.json'
    try:
        stat = path.stat()
    except OSError:
        return 'UNKNOWN'
    key, stamp = str(path), (stat.st_mtime_ns, stat.st_size)
    cached = _motion_details_cache.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    doc = read_json(path, {}) or {}
    processing, coverage = doc.get('processing') or {}, doc.get('coverage') or {}
    state = 'UNKNOWN'
    if coverage.get('observed_fingers'):
        state = 'YES'
    elif isinstance(processing.get('fingers'), dict) and processing['fingers']:
        state = 'YES'
    elif isinstance(processing.get('hands'), bool):
        state = 'YES' if processing['hands'] else 'NO'
    elif len(coverage.get('unavailable_fingers') or []) >= 30:
        state = 'NO'
    if len(_motion_details_cache) >= 512:
        _motion_details_cache.clear()
    _motion_details_cache[key] = (stamp, state)
    return state


def asset_details(record):
    """Read list metadata without opening Blender files or mutating old records."""
    meta = record.get('metadata') or {}
    kind = str(record.get('source') or meta.get('source') or 'file')
    count = int(record.get('frame_count', record.get('frames', 0)) or 0)
    fps = float(record.get('fps') or 30)
    duration = record.get('duration')
    if duration is None:
        duration = max(0, count - 1) / fps if fps > 0 else 0
    state = 'UNKNOWN'
    for field in ('has_fingers', 'detect_hands', 'hands', 'hand_landmarks'):
        if field in meta and meta[field] is not None:
            state = 'YES' if meta[field] else 'NO'
            break
    if state == 'UNKNOWN' and meta.get('motion_asset'):
        state = _motion_finger_state(meta['motion_asset'])
    return {'source_kind': kind, 'frame_count': count,
            'duration_seconds': max(0., float(duration)), 'has_fingers': state == 'YES',
            'finger_state': state}


def list_assets(query='', favorites_only=False, root=None, *, category='ALL', sort='NAME'):
    base = globals()['root'](root)
    terms = str(query).casefold().split()
    selected = str(category).upper()
    if selected not in {'ALL', 'MIXAMO', 'VIDEO', 'POSE', 'CUSTOM'}:
        raise ValueError('未知动作分类')
    records = []
    for record in _index(base)['assets'].values():
        kind = str(record.get('source', 'file')).upper()
        if selected != 'ALL' and not (kind == selected or selected == 'CUSTOM' and kind == 'FILE'):
            continue
        if favorites_only and not record.get('favorite'):
            continue
        haystack = ' '.join([record.get('title', ''), record.get('source', '')] + record.get('tags', [])).casefold()
        if all(term in haystack for term in terms):
            records.append(_public(record, base))
    if str(sort).upper() == 'RECENT':
        return sorted(records, key=lambda item: (item.get('created_at', ''), item['id']), reverse=True)
    if str(sort).upper() != 'NAME':
        raise ValueError('未知动作排序')
    return sorted(records, key=lambda item: (item['title'].casefold(), item['id']))


def _short_utf8(value, maximum=63):
    return str(value).encode('utf-8')[:maximum].decode('utf-8', errors='ignore')


def clean_title(value):
    title = str(value).strip()
    if not title or any(ord(c) < 32 for c in title):
        raise ValueError('请输入有效动作名称')
    if len(title.encode('utf-8')) > 63:
        raise ValueError('动作名称过长，请缩短')
    return title


def _unique_title(title, identity, records):
    titles = {str(item.get('title') or (item.get('metadata') or {}).get('title') or '').casefold()
              for item in records if item.get('id') != identity}
    if title.casefold() not in titles:
        return title
    token = identity if _SHA.fullmatch(str(identity)) else hashlib.sha256(str(identity or title).encode()).hexdigest()
    for width in (6, 8, 12, 16, 24, 32):
        suffix = ' · ' + token[:width]
        candidate = _short_utf8(title, 63-len(suffix.encode('utf-8')))+suffix
        if candidate.casefold() not in titles:
            return candidate
    raise ValueError('动作名称已存在，请换一个名称')


def generated_title(source, *, start_seconds=0., end_seconds=None, has_fingers=False,
                    is_photo=False, identity='', root=None):
    """Stable human-readable video/pose title; no job IDs or export timestamps."""
    stem = Path(str(source)).stem.strip() or '动作'
    if is_photo:
        suffix = ' · 姿势'
    else:
        start = float(start_seconds or 0)
        end = float(end_seconds) if end_seconds is not None else start
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            raise ValueError('视频时间范围无效')
        suffix = f' · {start:g}–{end:g}秒'
    if has_fingers and not is_photo:
        suffix += ' · 手指'
    title = _short_utf8(stem, 63-len(suffix.encode('utf-8')))+suffix
    if root is not None:
        base = globals()['root'](root)
        records = list(_index(base)['assets'].values()) + list(_queue(base)['requests'].values())
        title = _unique_title(title, identity, records)
    return title


def generated_identity(motion_json_sha, motion_npz_sha, metadata):
    """Identity includes source/trim/content, never a transient job ID or title."""
    payload = {'motion_json': motion_json_sha, 'motion_npz': motion_npz_sha,
               'input_sha256': str(metadata.get('input_sha256') or ''),
               'start_seconds': float(metadata.get('start_seconds') or 0),
               'end_seconds': metadata.get('end_seconds'),
               'source': metadata.get('source', 'video')}
    if payload['end_seconds'] is not None:
        payload['end_seconds'] = float(payload['end_seconds'])
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def get_asset(asset_id, root=None, verify=True):
    base = globals()['root'](root)
    record = _index(base)['assets'].get(str(asset_id))
    if record is None:
        raise KeyError('动作库条目不存在')
    return _public(record, base, verify)


def read_motion(record):
    try:
        from .motion_asset import read_asset
    except ImportError:
        from motion_asset import read_asset
    return read_asset(record['metadata']['motion_asset'])


def _tags(values):
    if isinstance(values, str):
        values = re.split('[,，;；]', values)
    return list(dict.fromkeys(str(x).strip()[:64] for x in values or [] if str(x).strip()))[:32]


def _copy_verified(source, destination, digest):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and file_hash(destination) == digest:
        return
    fd, name = tempfile.mkstemp(prefix='copy-', suffix='.part', dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, name)
        if file_hash(name) != digest or file_hash(source) != digest:
            raise ValueError('文件仍在变化，请稍后重试')
        os.replace(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)


def _queue(base):
    value = read_json(base / '.octap/queue.json', None)
    if value is None:
        return {'version': SCHEMA, 'requests': {}}
    if not isinstance(value, dict) or value.get('version') != SCHEMA or not isinstance(value.get('requests'), dict):
        raise ValueError('入库队列损坏，请保留文件并查看日志')
    return value


def enqueue(source_path=None, metadata=None, motion_path=None, root=None):
    """Copy a stable source and queue its semantic validation; never count it as an asset."""
    base = globals()['root'](root)
    meta = dict(metadata or {})
    meta.setdefault('thumbnail_character', (read_json(data_root()/'settings.json',{}) or {}).get('thumbnail_character','X_BOT'))
    json.dumps(meta, allow_nan=False)
    kind = str(meta.get('source', 'file'))
    if kind not in CATALOGS:
        meta.setdefault('original_source', kind)
    if kind in ('browser_download', 'mixamo_reference'):
        kind = 'mixamo'
    if kind not in CATALOGS:
        kind = 'file'
    meta['source'] = kind
    meta['tags'] = _tags(meta.get('tags'))
    original = Path(source_path).expanduser().resolve() if source_path else None
    motion_dir = Path(motion_path).expanduser().resolve() if motion_path else None
    if motion_dir:
        try:
            from .motion_asset import read_asset
        except ImportError:
            from motion_asset import read_asset
        motion_doc, _ = read_asset(motion_dir)
        json_sha = file_hash(motion_dir / 'motion.json')
        motion_hash = hashlib.sha256((json_sha + motion_doc['npz_sha256']).encode()).hexdigest()
        digest = (generated_identity(json_sha, motion_doc['npz_sha256'], meta)
                  if kind in ('video', 'pose') and meta.get('input_sha256') else motion_hash)
        if kind == 'custom' and meta.get('save_catalog'):
            selected = resolve_save_catalog(meta['save_catalog'], base)
            # Default saves must continue deduplicating pre-dialog custom assets.
            if selected['path'] != 'Custom':
                digest = hashlib.sha256((digest+'\n'+selected['id']).encode()).hexdigest()
    elif original:
        if original.suffix.lower() == '.blend' and kind == 'custom':
            if not original.is_file():
                raise ValueError('动作快照不存在')
        else:
            try:
                from .library import _validate
            except ImportError:
                from library import _validate
            _validate(original)
        digest = file_hash(original)
    else:
        raise ValueError('缺少动作源文件')
    rig_return = meta.get('rig_return_id')
    if rig_return:
        if not isinstance(rig_return,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',rig_return):
            raise ValueError('无效绑骨回导任务标识')
        digest = hashlib.sha256(('rig-return\n'+rig_return+'\n'+digest).encode()).hexdigest()
    rebuilding = str(meta.get('rebuild_asset_id') or '')
    if rebuilding:
        if not _SHA.fullmatch(rebuilding) or rebuilding not in _index(base)['assets']:
            raise ValueError('待重建资产不存在')
        digest = hashlib.sha256(('rebuild\n'+rebuilding).encode()).hexdigest()
    with _lock(base):
        doc = _queue(base)
        if motion_dir and kind in ('video','pose') and not rig_return and not rebuilding and digest != motion_hash:
            # 0.2.2 identified generated assets by Motion bytes alone. Restore
            # an already-imported result under that identity without rewriting
            # old records or publishing a second native Action.
            legacy = doc['requests'].get(motion_hash)
            old = _index(base)['assets'].get(motion_hash)
            def legacy_motion_matches(item):
                if not item or (item.get('metadata') or {}).get('input_sha256'):
                    return False
                if item.get('source', (item.get('metadata') or {}).get('source')) != kind:
                    return False
                try:
                    directory = _inside(base,item['motion_path'])
                    return (file_hash(directory/'motion.json') == json_sha and
                            file_hash(directory/'motion.npz') == motion_doc['npz_sha256'])
                except (KeyError,OSError,ValueError):
                    return False
            if legacy_motion_matches(old) and _public(old,base,verify=True)['available']:
                return dict(legacy or {}, id=motion_hash, status='complete', assets=[motion_hash],
                            title=old['title'], metadata=dict(old.get('metadata') or {}), duplicate=True)
            if legacy_motion_matches(legacy):
                digest = motion_hash
                # Failed legacy requests can be retried without changing the
                # identity scheme that their published asset will retain.
                meta.pop('input_sha256', None)
        previous = doc['requests'].get(digest)
        if previous and previous.get('status') == 'complete' and not rig_return:
            completed = _index(base)['assets']
            ids = previous.get('assets', [])
            if not ids or not all(identity in completed and _public(completed[identity],base,verify=True)['available'] for identity in ids):
                previous['status'] = 'failed'
        retained_states = ('queued', 'running') if rebuilding else ('queued', 'running', 'complete', 'skipped')
        source_file = ''
        if original and original.is_file():
            source_hash = file_hash(original)
            relative = original.relative_to(base) if original.is_relative_to(base) else None
            # Sources is the verified portable original, not a second private cache.
            if relative is not None and relative.parts[0].casefold() == 'sources':
                source_file = relative.as_posix()
                _inside(base, source_file)  # Also reject a symlink escaping this root.
            else:
                source_file = '.octap/sources/' + source_hash + original.suffix.lower()
                _copy_verified(original, _inside(base, source_file), source_hash)
        else:
            source_hash = digest
        relative_motion = ''
        if motion_dir:
            relative_motion = '.octap/motion/' + motion_hash
            destination = _inside(base, relative_motion)
            destination.mkdir(parents=True, exist_ok=True)
            for filename in ('motion.json', 'motion.npz'):
                _copy_verified(motion_dir / filename, destination / filename, file_hash(motion_dir / filename))
        if previous and previous.get('status') in retained_states:
            # A new download is also a repair source for an interrupted/broken cache.
            # Verify it before returning the duplicate, including pending requests.
            if source_file and previous.get('source_file') != source_file:
                previous.update(source_file=source_file, source_sha256=source_hash)
                atomic_json(base / '.octap/queue.json', doc)
            return dict(previous, duplicate=True)
        title = str(meta.get('title') or (original.stem if original else 'Motion'))
        if kind in ('video', 'pose') and not rebuilding:
            title = _unique_title(title, digest, list(_index(base)['assets'].values()) + list(doc['requests'].values()))
            meta['title'] = title
        request = {'id': digest, 'status': 'queued', 'source_sha256': source_hash,
                   'source_file': source_file, 'source_path': str(original) if original else '',
                   'motion_path': relative_motion, 'metadata': meta, 'created_at': _now(),
                   'title': title,
                   'attempts': int((previous or {}).get('attempts', 0))}
        doc['requests'][digest] = request
        atomic_json(base / '.octap/queue.json', doc)
        return request


def enqueue_rename(asset_id, title, root=None):
    """Queue one explicit title change with an optimistic native-file version."""
    base = globals()['root'](root)
    title = clean_title(title)
    with _lock(base):
        record = _index(base)['assets'].get(str(asset_id))
        if record is None:
            raise KeyError('动作库条目不存在')
        if not _public(record, base, verify=True)['available']:
            raise ValueError('资产缺失或损坏，不能重命名')
        digest = hashlib.sha256(('rename\n'+asset_id+'\n'+record['blend_sha256']+'\n'+title).encode()).hexdigest()
        doc = _queue(base)
        previous = doc['requests'].get(digest)
        if previous and previous.get('status') in ('queued', 'running', 'complete'):
            return dict(previous, duplicate=True)
        request = {'id':digest, 'operation':'rename', 'status':'queued', 'title':title,
                   'asset_id':asset_id, 'expected_blend_sha256':record['blend_sha256'],
                   'metadata':{'source':record['source']}, 'created_at':_now(),
                   'attempts':int((previous or {}).get('attempts', 0))}
        doc['requests'][digest] = request
        atomic_json(base/'.octap/queue.json', doc)
        return request


def commit_rename(asset_id, title, staged_blend, expected_blend_sha256, *, action_name=None, root=None):
    """Atomically replace native data; a journal repairs any later index failure.

    The original native file is retained under _trash/rename-* before commit.
    Only this asset's title, native hash, action name and update time change.
    """
    base = globals()['root'](root)
    title = clean_title(title)
    staged = _resolved(staged_blend)
    if _inside(base, '.octap/staging') not in staged.parents or not staged.is_file():
        raise ValueError('重命名必须先写入本库暂存目录')
    try:
        from .native_blend import is_blend
    except ImportError:
        from native_blend import is_blend
    if not is_blend(staged):
        raise ValueError('资产文件头无效')
    with _lock(base):
        index = _index(base)
        old = index['assets'].get(str(asset_id))
        if old is None:
            raise KeyError('动作库条目不存在')
        destination = _inside(base, old['asset_path'])
        if old['blend_sha256'] != expected_blend_sha256 or file_hash(destination) != expected_blend_sha256:
            raise ValueError('资产已变化，请刷新后重试')
        item = json.loads(json.dumps(old))
        item.update(title=title, action_name=action_name or title,
                    blend_sha256=file_hash(staged), updated_at=_now())
        backup = _inside(base, '_trash/rename-'+uuid.uuid4().hex)
        backup.mkdir()
        shutil.copy2(destination, backup/'asset.blend.trash')
        atomic_json(backup/'record.json', old)
        transaction = base/'.octap/transactions'/(asset_id+'.json')
        atomic_json(transaction, item)
        os.replace(staged, destination)
        atomic_json(base/'.octap/records'/(asset_id+'.json'), item)
        index['assets'][asset_id] = item
        index['updated_at'] = _now()
        atomic_json(base/'.octap/index.json', index)
        transaction.unlink(missing_ok=True)
        return _public(item, base)


def pending(root=None, statuses=('queued', 'running', 'failed')):
    base = globals()['root'](root)
    return [dict(item) for item in _queue(base)['requests'].values() if item.get('status') in statuses]


def update_request(request_id, changes, root=None):
    base = globals()['root'](root)
    with _lock(base):
        doc = _queue(base)
        item = doc['requests'][request_id]
        allowed = {'status', 'error', 'assets', 'job_id', 'owner_pid', 'attempts', 'message'}
        item.update({key: value for key, value in changes.items() if key in allowed})
        item['updated_at'] = _now()
        atomic_json(base / '.octap/queue.json', doc)
        return dict(item)


def retry(request_id, root=None):
    return update_request(request_id, {'status': 'queued', 'error': '', 'owner_pid': 0}, root)


def claim_next(root=None):
    """One writing owner per library, even when multiple Blender instances run."""
    base = globals()['root'](root)
    with _lock(base):
        doc = _queue(base)
        for item in doc['requests'].values():
            if item.get('status') == 'running':
                if _alive(item.get('owner_pid', 0)):
                    return None
                item['status'] = 'queued'
        candidates = [x for x in doc['requests'].values() if x.get('status') == 'queued']
        if not candidates:
            atomic_json(base / '.octap/queue.json', doc)
            return None
        item = min(candidates, key=lambda x: (x['created_at'], x['id']))
        item.update(status='running', owner_pid=os.getpid(), attempts=item.get('attempts', 0) + 1, updated_at=_now())
        atomic_json(base / '.octap/queue.json', doc)
        return dict(item)


def asset_identity(source_sha, take_key='', take_count=1):
    if not _SHA.fullmatch(source_sha):
        raise ValueError('无效源文件校验值')
    return source_sha if take_count == 1 else hashlib.sha256((source_sha + '\n' + take_key).encode()).hexdigest()


def _slug(title):
    clean = re.sub(r'[^\w\-]+', '-', str(title), flags=re.UNICODE).strip('-_.')[:70]
    return clean or 'motion'


def publish(staged_blend, record, motion_directory, thumbnail=None, root=None, *, replace_existing=False):
    """Commit a writer-validated .blend and a recoverable sidecar, then index it."""
    base = globals()['root'](root)
    item = json.loads(json.dumps(record, allow_nan=False))
    if not _SHA.fullmatch(item.get('id', '')):
        raise ValueError('无效动作标识')
    staged = _resolved(staged_blend)
    if _inside(base, '.octap/staging') not in staged.parents or not staged.is_file():
        raise ValueError('资产必须先写入本库暂存目录')
    try:
        from .native_blend import is_blend
    except ImportError:
        from native_blend import is_blend
    if not is_blend(staged):
        raise ValueError('资产文件头无效')
    try:
        from .motion_asset import read_asset
    except ImportError:
        from motion_asset import read_asset
    motion_directory = Path(motion_directory)
    motion_doc, _ = read_asset(motion_directory)
    json_sha = file_hash(motion_directory / 'motion.json')
    motion_sha = hashlib.sha256((json_sha + motion_doc['npz_sha256']).encode()).hexdigest()
    ensure_catalogs(base)
    saved_category = item.get('metadata', {}).get('save_catalog')
    selected_category = resolve_save_catalog(saved_category, base, create=True) if saved_category else None
    if item.get('asset_kind') == 'pose' and native_root(base) != base and not selected_category:
        ensure_resource_catalog('Poses', base, display_path='姿势')
    with _lock(base):
        index = _index(base)
        existing = index['assets'].get(item['id'])
        if existing and not replace_existing and _public(existing, base, verify=True)['available']:
            return _public(existing, base)
        relative_motion = '.octap/motion/' + motion_sha
        motion_dest = _inside(base, relative_motion)
        motion_dest.mkdir(parents=True, exist_ok=True)
        for filename in ('motion.json', 'motion.npz'):
            _copy_verified(motion_directory / filename, motion_dest / filename, file_hash(motion_directory / filename))
        kind = item.get('source', 'file')
        category = catalog(kind)
        if selected_category:
            category = selected_category
            item['category'] = category['path']
        elif valid_category(item.get('category','')):
            category = {'path':item['category'],'id':str(uuid.uuid5(NAMESPACE,item['category']))}
        if item.get('asset_kind') == 'pose' and native_root(base) != base and not selected_category:
            category = {'path':'Poses','id':str(uuid.uuid5(NAMESPACE,'Poses'))}
        filename = _slug(item['title']) + '-' + item['id'][:8] + '.blend'
        # Stable identity keeps its original file location across renamed titles
        # and thumbnail repairs, so Asset Browser never sees an abandoned copy.
        prefix = native_root(base).relative_to(base).as_posix()
        native_category = (prefix+'/' if prefix != '.' else '') + category['path']
        relative_asset = existing['asset_path'] if existing else native_category + '/' + filename
        destination = _inside(base, relative_asset)
        if destination.exists() and (not existing or existing.get('asset_path') != relative_asset):
            relative_asset = native_category + '/' + _slug(item['title']) + '-' + item['id'] + '.blend'
            destination = _inside(base, relative_asset)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            repair = _inside(base, '_trash/repair-' + uuid.uuid4().hex)
            repair.mkdir()
            shutil.copy2(destination, repair / (destination.name + '.trash'))
        item.update(version=SCHEMA, asset_path=relative_asset, blend_sha256=file_hash(staged),
                    motion_path=relative_motion, motion_json_sha256=json_sha,
                    motion_npz_sha256=motion_doc['npz_sha256'], catalog_id=category['id'],
                    tags=_tags(item.get('tags')), created_at=(existing or {}).get('created_at', _now()),
                    updated_at=_now())
        if thumbnail:
            thumb = _inside(base, '.octap/records/' + item['id'] + '.png')
            _copy_verified(Path(thumbnail), thumb, file_hash(thumbnail))
            item['thumbnail'] = thumb.relative_to(base).as_posix()
        transaction = base / '.octap/transactions' / (item['id'] + '.json')
        atomic_json(transaction, item)
        os.replace(staged, destination)
        atomic_json(base / '.octap/records' / (item['id'] + '.json'), item)
        index['assets'][item['id']] = item
        index['updated_at'] = _now()
        atomic_json(base / '.octap/index.json', index)
        transaction.unlink(missing_ok=True)
        return _public(item, base)


def rebuild_thumbnails(asset_ids=None, root=None):
    base = globals()['root'](root)
    entries = list_assets(root=base) if asset_ids is None else [get_asset(x,base,verify=False) for x in asset_ids]
    requests = []
    for item in entries:
        meta = dict(item.get('metadata') or {}, source=item['source'], title=item['title'],
                    rebuild_asset_id=item['id'], tags=item.get('tags',[]),favorite=item.get('favorite',False))
        requests.append(enqueue(item.get('source_path') or None,meta,item['metadata']['motion_asset'],base))
    return requests


def update_metadata(asset_id, metadata, root=None):
    base = globals()['root'](root)
    with _lock(base):
        index = _index(base)
        item = index['assets'][asset_id]
        for key in ('title', 'tags', 'favorite'):
            if key in metadata:
                item[key] = _tags(metadata[key]) if key == 'tags' else metadata[key]
        item['updated_at'] = _now()
        atomic_json(base / '.octap/records' / (asset_id + '.json'), item)
        atomic_json(base / '.octap/index.json', index)
        (base / '.octap/transactions' / (asset_id + '.json')).unlink(missing_ok=True)
        return _public(item, base)


def set_favorite(asset_id, value, root=None):
    return update_metadata(asset_id, {'favorite': bool(value)}, root)


def set_tags(asset_id, value, root=None):
    return update_metadata(asset_id, {'tags': value}, root)


def rebuild_index(root=None):
    base = globals()['root'](root)
    with _lock(base):
        previous = base / '.octap/index.json'
        if previous.is_file():
            shutil.copy2(previous, base / '.octap' / ('index-backup-' + uuid.uuid4().hex + '.json'))
        doc = {'version': SCHEMA, 'assets': _scan_records(base), 'updated_at': _now()}
        recovered = _committed_transactions(base)
        for asset_id, item in recovered.items():
            atomic_json(base / '.octap/records' / (asset_id + '.json'), item)
        atomic_json(previous, doc)
        for asset_id in recovered:
            (base / '.octap/transactions' / (asset_id + '.json')).unlink(missing_ok=True)
    return list_assets(root=base)


def trash(asset_id, root=None):
    base = globals()['root'](root)
    with _lock(base):
        index = _index(base)
        record = index['assets'][asset_id]
        token = asset_id[:8] + '-' + uuid.uuid4().hex[:12]
        folder = _inside(base, '_trash/' + token)
        folder.mkdir()
        atomic_json(folder / 'record.json', record)
        asset = _inside(base, record['asset_path'])
        if asset.exists():
            # Blender scans every .blend below a registered library, including
            # our recycle bin. Keep the bytes restorable without publishing it.
            asset.replace(folder / 'asset.blend.trash')
        (base / '.octap/records' / (asset_id + '.json')).unlink(missing_ok=True)
        del index['assets'][asset_id]
        atomic_json(base / '.octap/index.json', index)
        (base / '.octap/transactions' / (asset_id + '.json')).unlink(missing_ok=True)
        # Content-addressed source/motion/thumbnail payloads stay for restore/dedup.
        return {'trash_id': token, 'id': asset_id, 'path': str(folder)}


def migrate_trash_previews(root=None):
    """Explicitly hide verified legacy recycle files from Blender's scanner.

    Only the filename changes; records, native bytes and live assets stay put.
    Calling this again is harmless. A conflicting destination is never replaced.
    """
    base = globals()['root'](root)
    migrated = []
    with _lock(base):
        for record_path in sorted((base / '_trash').glob('*/record.json')):
            folder = _inside(base, record_path.parent.relative_to(base))
            source = folder / 'asset.blend'
            if not source.is_file():
                continue
            record = read_json(record_path, None)
            if not record or not _SHA.fullmatch(str(record.get('id', ''))):
                raise ValueError('回收记录不存在或损坏')
            digest = file_hash(source)
            if digest != record.get('blend_sha256'):
                raise ValueError('回收资产缺失或损坏')
            destination = folder / 'asset.blend.trash'
            if destination.exists():
                raise FileExistsError('回收备份已存在，未覆盖')
            source.rename(destination)
            migrated.append({'source': str(source), 'destination': str(destination),
                             'sha256': digest, 'id': record['id']})
    return migrated


def restore(trash_id, root=None):
    base = globals()['root'](root)
    if Path(trash_id).name != trash_id or '/' in trash_id or '\\' in trash_id:
        raise ValueError('无效回收站标识')
    with _lock(base):
        folder = _inside(base, '_trash/' + trash_id)
        record = read_json(folder / 'record.json', None)
        if not record or not _SHA.fullmatch(record.get('id', '')):
            raise ValueError('回收记录不存在')
        index = _index(base)
        destination = _inside(base, record['asset_path'])
        if record['id'] in index['assets'] or destination.exists():
            raise FileExistsError('同一动作已存在，未覆盖')
        source = folder / 'asset.blend.trash'
        if not source.is_file():
            source = folder / 'asset.blend'  # Legacy recycle bins remain restorable.
        if not source.is_file() or file_hash(source) != record['blend_sha256']:
            raise ValueError('回收资产缺失或损坏')
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.replace(destination)
        atomic_json(base / '.octap/records' / (record['id'] + '.json'), record)
        index['assets'][record['id']] = record
        atomic_json(base / '.octap/index.json', index)
        atomic_json(folder / 'restored.json', {'at': _now(), 'asset': record['id']})
        return _public(record, base, verify=True)


def legacy_records(path=None):
    """Read old SQLite without CREATE TABLE, migrations, or write locks."""
    database = Path(path) if path else data_root() / 'library/index.sqlite3'
    if not database.is_file():
        return []
    connection = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        return [json.loads(row[0]) for row in connection.execute('SELECT record FROM assets ORDER BY id')]
    finally:
        connection.close()


def migrate_legacy(path=None, root=None):
    results, errors = [], []
    for entry in legacy_records(path):
        try:
            meta = dict(entry.get('metadata') or {})
            meta.update(title=entry.get('title'), tags=entry.get('tags', []), favorite=entry.get('favorite', False),
                        legacy_id=entry['id'], source=entry.get('source', 'file'))
            results.append(enqueue(entry['cache_path'], meta, meta.get('motion_asset'), root))
        except (OSError, ValueError) as exc:
            errors.append({'id': entry.get('id'), 'error': str(exc)})
    return {'requests': results, 'errors': errors, 'legacy_count': len(results) + len(errors)}
