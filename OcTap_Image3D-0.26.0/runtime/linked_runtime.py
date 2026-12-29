"""Explicit local resource bindings; catalogs pin bytes, bindings only locate them."""
import hashlib
import json
import os
from pathlib import Path
import uuid

_VERIFIED = {}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def bindings(root, name):
    root = Path(root).resolve()
    data = json.loads((root / (name + '_runtime.json')).read_text(encoding='utf8'))
    if data.get('version') != 1 or not isinstance(data.get('roots'), dict):
        raise ValueError('资源连接配置无效')
    result = {}
    for key, value in data['roots'].items():
        path = Path(value)
        result[key] = (path if path.is_absolute() else root / path).resolve()
    return result


def verify(root, name, catalog, *, full=False, cancel=lambda: False, progress=None):
    paths = bindings(root, name)
    # Share completed checksum work between the protocol worker and its CUDA
    # child. Changed file identities/catalogs are always hashed again.
    cache_path = Path(root) / ('.' + name + '-verified.json')
    catalog_hash = hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()
    try:
        cache = json.loads(cache_path.read_text(encoding='utf8'))
        cached = cache['files'] if cache.get('catalog') == catalog_hash and isinstance(cache.get('files'),dict) else {}
    except (OSError, ValueError, KeyError, TypeError):
        cached = {}
    checked = {}
    python = paths['python'] / 'venv/Scripts/python.exe'
    if not python.is_file():
        raise ValueError('共享 CUDA 环境不存在：' + str(python))
    for i, entry in enumerate(catalog['files']):
        if cancel():
            raise InterruptedError('资源校验已取消')
        relative = Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('资源清单路径无效')
        path = paths[entry['root']] / relative
        if not path.is_file() or path.stat().st_size != entry['size']:
            raise ValueError('资源缺少或大小不符：' + str(path))
        stat = path.stat()
        identity = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, entry['sha256'])
        key = str(path)
        if full and identity not in _VERIFIED and cached.get(key) != list(identity[1:]):
            h = hashlib.sha256()
            with path.open('rb') as stream:
                while chunk := stream.read(16 << 20):
                    if cancel():
                        raise InterruptedError('资源校验已取消')
                    h.update(chunk)
            if h.hexdigest() != entry['sha256']:
                raise ValueError('资源 SHA256 不符：' + str(path))
            _VERIFIED[identity] = True
        checked[key] = list(identity[1:])
        if progress:
            progress('verify_runtime', dict(completed=i+1, total=len(catalog['files']), detail='校验 ' + name))
    if full:
        temporary = cache_path.with_name(cache_path.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            temporary.write_text(json.dumps(dict(catalog=catalog_hash, files=checked)), encoding='utf8')
            os.replace(temporary, cache_path)
        except OSError:
            # Read-only resource locations still work, with fresh checks next run.
            if temporary.exists():temporary.unlink()
    return paths
