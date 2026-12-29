"""Content-addressed local motion library; no Blender or network dependency."""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import re
import shutil
import sqlite3
import struct
import tempfile

try:
    from .storage import data_root, atomic_json, file_hash
except ImportError:  # standalone worker
    from storage import data_root, atomic_json, file_hash

SUPPORTED_EXTENSIONS = {'.fbx', '.bvh', '.glb', '.gltf'}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _library_root():
    root = data_root() / 'library'
    root.mkdir(parents=True, exist_ok=True)
    return root


def _database():
    connection = sqlite3.connect(str(_library_root() / 'index.sqlite3'), timeout=30)
    connection.execute('CREATE TABLE IF NOT EXISTS assets (id TEXT PRIMARY KEY, record TEXT NOT NULL)')
    return connection


def _tags(values):
    if isinstance(values, str):
        values = re.split(r'[,，;；]', values)
    return list(dict.fromkeys(str(x).strip()[:64] for x in (values or []) if str(x).strip()))[:32]


def _validate(path):
    """Reject incomplete/common wrong downloads; Blender still validates animation."""
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError('支持 FBX、BVH、GLB 和内嵌资源的 glTF 文件')
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError('动作文件不存在或为空')
    with path.open('rb') as stream:
        head = stream.read(65536)
    suffix = path.suffix.lower()
    if suffix == '.fbx':
        binary = head.startswith(b'Kaydara FBX Binary  \x00\x1a\x00') and len(head) >= 27
        ascii_fbx = b'FBXHeaderExtension' in head and b'FBXVersion' in head
        if not (binary or ascii_fbx):
            raise ValueError('FBX 文件头无效，可能是未完成下载或网页错误内容')
    elif suffix == '.glb':
        if len(head) < 20 or head[:4] != b'glTF':
            raise ValueError('GLB 文件头无效')
        version, length = struct.unpack('<II', head[4:12])
        if version != 2 or length != path.stat().st_size:
            raise ValueError('GLB 版本不支持或文件未下载完整')
    elif suffix == '.gltf':
        try:
            document = json.loads(path.read_text(encoding='utf-8-sig'))
            if str(document.get('asset',{}).get('version')) != '2.0':
                raise ValueError('glTF版本不支持')
            for entry in document.get('buffers',[]) + document.get('images',[]):
                uri = entry.get('uri','')
                if uri and not uri.startswith('data:'):
                    raise ValueError('glTF包含外部资源，请打包导出GLB后导入')
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError, TypeError) as exc:
            raise ValueError('glTF文件无效') from exc
    elif not (b'HIERARCHY' in head and b'ROOT' in head):
        raise ValueError('BVH 文件头无效')
    if suffix == '.bvh':
        # The motion section can occur after a large hierarchy.
        with path.open('r', encoding='utf-8-sig', errors='replace') as stream:
            found_motion = found_frames = found_time = False
            for line in stream:
                found_motion |= line.strip() == 'MOTION'
                found_frames |= bool(re.match(r'\s*Frames\s*:\s*[1-9][0-9]*\s*$', line))
                found_time |= bool(re.match(r'\s*Frame Time\s*:\s*[0-9.]+', line))
                if found_motion and found_frames and found_time:
                    break
            if not (found_motion and found_frames and found_time):
                raise ValueError('BVH 缺少有效动作帧信息')


def _public(record, verify=False):
    result = dict(record)
    result['available'] = Path(result['cache_path']).is_file()
    result['integrity'] = 'unchecked' if result['available'] else 'missing'
    if verify and result['available']:
        result['available'] = file_hash(result['cache_path']) == result['sha256']
        result['integrity'] = 'ok' if result['available'] else 'mismatch'
    return result


def _load(connection, asset_id):
    row = connection.execute('SELECT record FROM assets WHERE id = ?', (asset_id,)).fetchone()
    if row is None:
        raise KeyError('动作库条目不存在：' + str(asset_id))
    return json.loads(row[0])


def _save(connection, record):
    connection.execute('INSERT OR REPLACE INTO assets(id,record) VALUES (?,?)',
                       (record['id'], json.dumps(record, ensure_ascii=False)))


def add_asset(filepath, metadata=None):
    path = Path(filepath).expanduser().resolve()
    _validate(path)
    metadata = dict(metadata or {})
    # Validate metadata before copying, and never let it override cache identity.
    json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    digest = file_hash(path)
    destination = _library_root() / 'files' / digest[:2] / (digest + path.suffix.lower())
    destination.parent.mkdir(parents=True, exist_ok=True)
    timestamp = _now()
    variant = {
        'source': str(metadata.get('source', 'local')),
        'source_path': str(path),
        'parameters': metadata.get('parameters', {}),
        'character': metadata.get('character', {}),
        'animation_id': str(metadata.get('animation_id', '')),
    }
    with closing(_database()) as connection, connection:
        connection.execute('BEGIN IMMEDIATE')
        # Serialize installation across Blender and bridge processes. On Windows,
        # replacing a file while another importer hashes it would otherwise fail.
        if not destination.is_file() or file_hash(destination) != digest:
            fd, temporary = tempfile.mkstemp(prefix=digest + '.', suffix='.part', dir=destination.parent)
            os.close(fd)
            try:
                shutil.copyfile(path, temporary)
                if file_hash(temporary) != digest:
                    raise ValueError('源文件在入库时发生变化，请重新导入')
                os.replace(temporary, destination)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        try:
            record = _load(connection, digest)
            if variant not in record['variants']:
                record['variants'].append(variant)
            record['tags'] = _tags(record.get('tags', []) + _tags(metadata.get('tags')))
            record['updated_at'] = timestamp
            # Recover a missing or corrupted cached file without losing user's title.
            record['cache_path'] = str(destination)
        except KeyError:
            record = {
                'id': digest, 'sha256': digest, 'title': str(metadata.get('title') or path.stem),
                'source_path': str(path), 'cache_path': str(destination),
                'source': variant['source'], 'parameters': variant['parameters'],
                'character': variant['character'], 'animation_id': variant['animation_id'],
                'size': destination.stat().st_size, 'format': path.suffix.lower()[1:],
                'created_at': timestamp, 'updated_at': timestamp,
                'tags': _tags(metadata.get('tags')), 'favorite': bool(metadata.get('favorite', False)),
                'variants': [variant], 'metadata': metadata,
                'validation': 'file_signature',
            }
            for key in ('thumbnail', 'duration', 'fps', 'frame_start', 'frame_end', 'actions'):
                if key in metadata:
                    record[key] = metadata[key]
        _save(connection, record)
    return _public(record)


def list_assets(query='', favorites_only=False):
    terms = str(query).casefold().split()
    with closing(_database()) as connection:
        records = [json.loads(row[0]) for row in connection.execute('SELECT record FROM assets')]
    results = []
    for record in records:
        if favorites_only and not record.get('favorite'):
            continue
        haystack = ' '.join([record.get('title', ''), record.get('source', ''),
                             Path(record['source_path']).name] + record.get('tags', [])).casefold()
        if all(term in haystack for term in terms):
            results.append(_public(record))
    return sorted(results, key=lambda item: (not item.get('favorite', False), item['title'].casefold(), item['id']))


def get_asset(asset_id):
    with closing(_database()) as connection:
        return _public(_load(connection, str(asset_id)), verify=True)


def _update(asset_id, callback):
    with closing(_database()) as connection, connection:
        connection.execute('BEGIN IMMEDIATE')
        record = _load(connection, str(asset_id))
        callback(record)
        record['updated_at'] = _now()
        _save(connection, record)
    return _public(record)


def set_favorite(asset_id, value):
    return _update(asset_id, lambda record: record.update(favorite=bool(value)))


def set_tags(asset_id, tags):
    return _update(asset_id, lambda record: record.update(tags=_tags(tags)))


def update_metadata(asset_id, metadata):
    """Store measured Blender metadata; identity/source/cache keys are immutable."""
    metadata = dict(metadata)
    json.dumps(metadata, allow_nan=False)
    def update(record):
        record.setdefault('metadata', {}).update(metadata)
        for key in ('title', 'duration', 'fps', 'frame_start', 'frame_end', 'thumbnail', 'actions'):
            if key in metadata:
                record[key] = metadata[key]
    return _update(asset_id, update)


def scan_folder(folder):
    directory = Path(folder).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError('请选择存在的动作目录')
    results, errors, seen = [], [], set()
    for path in sorted(directory.rglob('*')):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                record = add_asset(path)
                if record['id'] not in seen:
                    results.append(record)
                    seen.add(record['id'])
            except (OSError, ValueError) as exc:
                errors.append({'path': str(path), 'message': str(exc)})
    atomic_json(_library_root() / 'last_scan.json', {
        'folder': str(directory), 'completed_at': _now(), 'count': len(results), 'errors': errors,
    })
    return results
