"""Pinned, private CPython bootstrap for base AI; no work happens on import."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
import urllib.request
import uuid
import zipfile

HERE = Path(__file__).resolve().parent


def specification():
    return json.loads((HERE / 'base_python.json').read_text(encoding='utf-8'))


def bundle_entry():
    spec = specification()
    return {'file': 'python/' + spec['filename'], 'version': spec['version'],
            'size': spec['size'], 'sha256': spec['sha256']}


def _check_cancel(cancel):
    if cancel():
        raise InterruptedError('Python 准备已取消')


def _no_links(path):
    for part in (Path(path), *Path(path).parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise RuntimeError('Python 路径不能是链接或重解析目录')


def _relative(name):
    path = PurePosixPath(name)
    if (not name or '\\' in name or ':' in name or path.is_absolute()
            or any(part in ('', '.', '..') for part in name.split('/'))):
        raise RuntimeError('Python 包包含非法路径')
    return path


def _hash(stream, cancel):
    digest = hashlib.sha256()
    while block := stream.read(1024 * 1024):
        _check_cancel(cancel)
        digest.update(block)
    return digest.hexdigest()


def verify_archive(path, cancel=lambda: False):
    _check_cancel(cancel)
    path = Path(path)
    _no_links(path)
    spec = specification()
    if not path.is_file() or path.stat().st_size != spec['size']:
        raise RuntimeError('Python 包缺失或大小不匹配')
    with path.open('rb') as stream:
        if _hash(stream, cancel) != spec['sha256']:
            raise RuntimeError('Python 包 SHA256 不匹配')
    return path


def _copy_verified(source, target, spec, cancel, progress=lambda *_: None):
    _no_links(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.' + uuid.uuid4().hex + '.part')
    try:
        digest, size, last = hashlib.sha256(), 0, 0.
        with temporary.open('xb') as output:
            while block := source.read(1024 * 1024):
                _check_cancel(cancel)
                size += len(block)
                if size > spec['size']:
                    raise RuntimeError('Python 包超过大小限制')
                digest.update(block)
                output.write(block)
                if time.monotonic() - last > .5:
                    progress('download', {'detail': 'Python 3.11', 'completed': size, 'total': spec['size']})
                    last = time.monotonic()
            output.flush()
            os.fsync(output.fileno())
        _check_cancel(cancel)
        if size != spec['size'] or digest.hexdigest() != spec['sha256']:
            raise RuntimeError('Python 包大小或 SHA256 不匹配')
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_archive(path, progress=lambda *_: None, cancel=lambda: False):
    """Only explicit online preparation/building calls this function."""
    _check_cancel(cancel)
    path, spec = Path(path), specification()
    if path.exists():
        return verify_archive(path, cancel)
    progress('download', {'detail': 'Python 3.11', 'total': spec['size']})
    request = urllib.request.Request(spec['url'], headers={'Accept-Encoding': 'identity'})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 200 or not response.url.startswith('https://'):
            raise RuntimeError('Python 下载响应无效')
        length = response.headers.get('Content-Length')
        if length is not None and int(length) != spec['size']:
            raise RuntimeError('Python 下载长度不匹配')
        _copy_verified(response, path, spec, cancel, progress)
    return path


def _members(archive):
    spec = specification()
    files, seen, total = {}, set(), 0
    for info in archive.infolist():
        name = info.filename.rstrip('/')
        _relative(name)
        folded = name.casefold()
        if folded in seen or stat.S_ISLNK(info.external_attr >> 16):
            raise RuntimeError('Python 包含重复路径或链接')
        seen.add(folded)
        if info.is_dir():
            continue
        files[name] = info
        total += info.file_size
    if total != spec['expanded_size'] or not set(spec['required_files']) <= set(files):
        raise RuntimeError('Python 解包文件清单不匹配')
    return files


def _verify_tree(archive, destination, cancel):
    files = _members(archive)
    actual = set()
    for path in destination.rglob('*'):
        _check_cancel(cancel)
        _no_links(path)
        if path.is_file():
            actual.add(path.relative_to(destination).as_posix())
    if actual != set(files):
        raise RuntimeError('独立 Python 文件缺失或存在额外文件，请检查环境')
    for name, info in files.items():
        path = destination / str(_relative(name))
        if path.stat().st_size != info.file_size:
            raise RuntimeError('独立 Python 文件大小不匹配：' + name)
        with path.open('rb') as installed, archive.open(info) as original:
            if _hash(installed, cancel) != _hash(original, cancel):
                raise RuntimeError('独立 Python 文件损坏：' + name)


def cached_archive(root):
    return Path(root) / 'downloads/python' / specification()['filename']


def installed_python(root, cancel=lambda: False):
    root = Path(root)
    destination = root / 'python'
    _no_links(destination)
    if not destination.exists():
        return None
    source = verify_archive(cached_archive(root), cancel)
    with zipfile.ZipFile(source) as archive:
        _verify_tree(archive, destination, cancel)
    return root / specification()['python']


def ensure(root, progress=lambda *_: None, cancel=lambda: False, *, archive=None, allow_network=False):
    """Install a complete immutable Python tree with one directory rename."""
    _check_cancel(cancel)
    root, spec = Path(root), specification()
    _no_links(root)
    marker = root / '.isb-runtime.json'
    _no_links(marker)
    if (not marker.is_file() or marker.stat().st_size > 65536
            or json.loads(marker.read_text(encoding='utf-8')).get('owner') != 'image-scene-builder-runtime-v1'):
        raise RuntimeError('Python 只能安装到本插件已认领的基础环境')
    # A user may clean downloads after installation. Restore only the missing
    # trusted archive before checking the immutable tree; never overwrite a
    # corrupt cached archive or an existing Python file.
    _no_links(root / 'python')
    source = cached_archive(root)
    _no_links(source)
    if source.exists():
        verify_archive(source, cancel)
    elif archive is not None:
        name = bundle_entry()['file']
        if archive.getinfo(name).file_size != spec['size']:
            raise RuntimeError('Python 离线包大小不匹配')
        progress('extract_python', {'detail': 'Python 3.11'})
        with archive.open(name) as stream:
            _copy_verified(stream, source, spec, cancel)
    elif allow_network:
        fetch_archive(source, progress, cancel)
    else:
        raise RuntimeError('需要包含 Python 的新版基础离线包')
    existing = installed_python(root, cancel)
    if existing is not None:
        return existing
    if shutil.disk_usage(root).free < spec['expanded_size'] + spec['size']:
        raise RuntimeError('独立 Python 空间不足，请预留 100 MB')
    destination = root / 'python'
    temporary = root / ('.python-' + uuid.uuid4().hex + '.part')
    temporary.mkdir()
    try:
        with zipfile.ZipFile(source) as package:
            for name, info in _members(package).items():
                _check_cancel(cancel)
                path = temporary / str(_relative(name))
                path.parent.mkdir(parents=True, exist_ok=True)
                with package.open(info) as original, path.open('xb') as output:
                    while block := original.read(1024 * 1024):
                        _check_cancel(cancel)
                        output.write(block)
            _verify_tree(package, temporary, cancel)
        _check_cancel(cancel)
        if destination.exists():
            raise RuntimeError('Python 目录已存在，拒绝覆盖')
        os.rename(temporary, destination)
    finally:
        # This unique staging directory is always an immediate child of root.
        _no_links(temporary)
        if temporary.parent.resolve() != root.resolve():
            raise RuntimeError('Python 临时目录超出环境目录')
        if temporary.exists():
            shutil.rmtree(temporary)
    return root / spec['python']
