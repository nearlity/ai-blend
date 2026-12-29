"""Install the self-contained Generate resource archive through the shared wizard.

File work runs off Blender's UI thread. Only a newly created staging tree is
removed on failure; existing runtimes are never overwritten or merged.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import threading
import time
import uuid
import zipfile

try:
    from .mesh_asset import no_links
except ImportError:
    from mesh_asset import no_links

MANIFEST = 'resource-manifest.json'
ENVS = ('env', 'env_hy', 'env_hi3d', 'env_klein')
REQUIRED = {'relocate_resources.py', 'INSTALLED', 'INSTALLED_HY', 'INSTALLED_HI3D',
            'INSTALLED_KLEIN', 'engine/generate.py', 'engine_hy/generate_hy.py',
            'engine_hi3d/hi3d_server.py'}
REQUIRED.update(env + suffix for env in ENVS for suffix in ('/pyvenv.cfg', '/Scripts/python.exe'))


def _file_path(path):
    """Use Windows extended paths even when Blender lacks longPathAware."""
    path = Path(path).absolute()
    value = str(path)
    if os.name != 'nt' or value.startswith('\\\\?\\'):
        return path
    if value.startswith('\\\\'):
        return Path('\\\\?\\UNC\\' + value[2:])
    return Path('\\\\?\\' + value)


def _relative(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or '\\' in name or ':' in name
            or any(part in ('', '.', '..') or part.endswith((' ', '.')) for part in name.split('/'))):
        raise ValueError('Generate 资源包含非法路径：' + name)
    return path


def _manifest(archive):
    info = archive.getinfo(MANIFEST)
    if info.file_size > 40 * 1024**2:
        raise ValueError('Generate 资源清单过大')
    raw = archive.read(info)
    value = json.loads(raw)
    records = value.get('files')
    if value.get('schema') != 1 or not isinstance(records, list) or len(records) > 200000:
        raise ValueError('Generate 资源清单格式无效')
    files = {}
    for item in records:
        name = item['path']; _relative(name)
        if name in files or not isinstance(item['size'], int) or item['size'] < 0:
            raise ValueError('Generate 资源清单重复或大小无效')
        if not re.fullmatch('[0-9a-f]{64}', item['sha256']):
            raise ValueError('Generate 资源校验值无效')
        files[name] = item
    if not REQUIRED <= files.keys():
        raise ValueError('Generate 资源缺少运行环境或引擎')
    entries = archive.infolist()
    names = [i.filename for i in entries]
    if len(names) != len(set(n.casefold() for n in names)) or set(names) != set(files) | {MANIFEST}:
        raise ValueError('Generate 资源文件与清单不一致')
    for entry in entries:
        _relative(entry.filename)
        if entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
            raise ValueError('Generate 资源不能包含链接或加密文件')
        if entry.filename != MANIFEST and entry.file_size != files[entry.filename]['size']:
            raise ValueError('Generate 资源大小不匹配：' + entry.filename)
    size = sum(item['size'] for item in files.values())
    if size > 256 * 1024**3:
        raise ValueError('Generate 资源超过大小限制')
    return files, raw, size


def inspect_bundle(path):
    display = Path(path).absolute()
    path = no_links(_file_path(display))
    with zipfile.ZipFile(path) as archive:
        files, raw, size = _manifest(archive)
    identity = path.stat()
    # Keep the session small; the full 100k-file manifest stays in the archive.
    return dict(feature='generate', path=str(display), size=identity.st_size,
                mtime_ns=identity.st_mtime_ns, payload_bytes=size,
                required_bytes=size + 512 * 1024**2, files=len(files),
                manifest_sha256=hashlib.sha256(raw).hexdigest())


def verify_root(root):
    root = no_links(_file_path(root))
    if (root / 'components-installed.json').is_file():
        try:
            from . import resource_components
        except ImportError:
            import resource_components
        return resource_components.verify_root(root)
    for name in REQUIRED:
        if not no_links(root / name).is_file():
            raise ValueError('Generate 资源不完整：' + name)
    for env in ENVS:
        cfg = (root / env / 'pyvenv.cfg').read_text(encoding='utf8')
        home = next((line.split('=', 1)[1].strip() for line in cfg.splitlines()
                     if line.startswith('home =')), '')
        base = home.replace('\\', '/').rstrip('/').rsplit('/', 1)[-1]
        if not base or not no_links(root / 'python' / base / 'python.exe').is_file():
            raise ValueError('Generate 资源缺少包内 Python：' + env)
    return str(root)


def install(bundle, target, progress=lambda **kw: None, cancel=lambda: False):
    display = Path(target).absolute()
    target = no_links(_file_path(display))
    if target.exists():
        raise ValueError('目标目录已存在，请连接已有资源或选择空的安装位置：' + str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.parent / ('.generate-install-' + uuid.uuid4().hex)
    stage.mkdir()
    root = stage.resolve(strict=True)
    completed = 0; last = 0.
    try:
        current = inspect_bundle(bundle['path'])
        if any(current[k] != bundle[k] for k in ('size', 'mtime_ns', 'manifest_sha256')):
            raise ValueError('Generate 资源包已改变，请重新选择')
        with zipfile.ZipFile(_file_path(bundle['path'])) as archive:
            files, raw, total = _manifest(archive)
            for name, spec in files.items():
                if cancel(): raise InterruptedError('已取消 Generate 资源安装')
                output = no_links(root / Path(*_relative(name).parts))
                if not output.resolve().is_relative_to(root):
                    raise ValueError('资源文件超出安装目录')
                output.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256(); size = 0
                with archive.open(name) as source, output.open('xb') as stream:
                    while chunk := source.read(8 * 1024**2):
                        if cancel(): raise InterruptedError('已取消 Generate 资源安装')
                        stream.write(chunk); digest.update(chunk)
                        size += len(chunk); completed += len(chunk)
                        if time.monotonic() - last > .25:
                            progress(detail='安装 Generate3D · 校验并解压', file=name,
                                     completed=completed, total=total)
                            last = time.monotonic()
                if size != spec['size'] or digest.hexdigest() != spec['sha256']:
                    raise ValueError('Generate 文件校验失败：' + name)
            (root / MANIFEST).write_bytes(raw)
        verify_root(root)
        if cancel(): raise InterruptedError('已取消 Generate 资源安装')
        receipt = dict(status='PASS', files=len(files), bytes=completed,
                       manifest_sha256=current['manifest_sha256'], crc_sha256_verified=True)
        (root / 'installation.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')
        # Windows rename fails if target exists; never replace a previous runtime.
        root.rename(target)
        return dict(root=str(display), **receipt)
    finally:
        # This exact random staging directory was created above, under target.parent.
        if stage.exists():
            checked = no_links(stage).resolve(strict=True)
            if checked != root or checked.parent != target.parent.resolve():
                raise ValueError('暂存目录位置改变，停止清理')
            shutil.rmtree(checked)


class Installer:
    def __init__(self, bundle, target):
        self.progress = {}; self.result = None; self.error = None
        self.cancelled = threading.Event(); self.lock = threading.Lock()
        def update(**value):
            with self.lock: self.progress.update(value)
        def work():
            try: self.result = install(bundle, target, update, self.cancelled.is_set)
            except Exception as exc: self.error = str(exc)
        self.thread = threading.Thread(target=work, name='OcTap resource install', daemon=True)
        self.thread.start()

    def poll(self):
        if self.thread.is_alive(): return None
        if self.error: raise RuntimeError(self.error)
        return self.result

    def close(self):
        self.cancelled.set()

