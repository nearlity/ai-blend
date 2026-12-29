"""Restore the previs worker from a verified bundled copy or extension ZIP."""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import zipfile
import zlib

from . import __version__
from . import version_guard
from .offline_packages import no_links
from .version_guard import PREVIS_WORKER as WORKER, REPAIR_MANIFEST as MANIFEST


BACKUP = 'assets/previs_worker_backup.dat'
ZIP_LIMIT = 128 * 1024 * 1024
MANIFEST_LIMIT = 256 * 1024
# These 1.0.43 builds ship the same worker and predate the bundled backup.
LEGACY_ARCHIVES = {
    '1.0.43': {
        'cf922bf5d3fd919dcecf0d4c23798da7ce9f9291ae6e9f91cb69fbbe4dadfcc9',
        '085f51b19f1af63cc3c1ee7330b41c9ea466fdc745046763cf0c311d3f210b10',
        '9bc1e1f48e7207ed304b2723475f17bc3ee984865905a0645bffdaef46c980f5',
        '45117b3a89e1fb9fc2ac51229faf2e746fee01dc6bd25c53a98d5c5608d3c82c',
    },
}
BAD_ZIP = '安装包校验失败。请选择当前版本的完整 OcTap Motion ZIP。'


class WorkerUnavailable(ValueError):
    pass


class BundledBackupUnavailable(ValueError):
    pass


def _read_manifest(path):
    try:
        with path.open('rb') as stream:
            raw = stream.read(MANIFEST_LIMIT + 1)
        if len(raw) > MANIFEST_LIMIT:
            raise ValueError('catalog too large')
        data = json.loads(raw)
        entries = data['files']
        if data['schema'] != 1 or not isinstance(entries, dict) or WORKER not in entries or MANIFEST in entries:
            raise ValueError('invalid catalog')
        size, digest = entries[WORKER]
        if (type(size) is not int or not 0 < size <= ZIP_LIMIT or not isinstance(digest, str)
                or len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest)):
            raise ValueError('invalid worker entry')
        return raw, entries
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError('本机修复校验文件不可用，请用完整 ZIP 重新安装插件。') from exc


def _compatible_legacy(stream):
    hashes = LEGACY_ARCHIVES.get(__version__)
    if not hashes:
        return False
    stream.seek(0)
    stamp = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        stamp.update(block)
    return stamp.hexdigest() in hashes


def _verified_worker(source, manifest, files):
    with source.open('rb') as stream:
        if not 0 < os.fstat(stream.fileno()).st_size <= ZIP_LIMIT:
            raise ValueError(BAD_ZIP)
        with zipfile.ZipFile(stream) as archive:
            entries = archive.infolist()
            members = {info.filename: info for info in entries}
            if len(members) != len(entries):
                raise ValueError(BAD_ZIP)
            catalog = members.get(MANIFEST)
            if catalog is None or catalog.file_size != len(manifest) or archive.read(catalog) != manifest:
                if not _compatible_legacy(stream):
                    raise ValueError(BAD_ZIP)
            else:
                if members.keys() != files.keys() | {MANIFEST}:
                    raise ValueError(BAD_ZIP)
                for name, (size, checksum) in files.items():
                    info = members[name]
                    mode = stat.S_IFMT(info.external_attr >> 16)
                    if mode not in (0, stat.S_IFREG) or info.flag_bits & 1 or info.file_size != size:
                        raise ValueError(BAD_ZIP)
                    with archive.open(info) as entry:
                        digest = hashlib.sha256()
                        for block in iter(lambda: entry.read(1024 * 1024), b''):
                            digest.update(block)
                    if digest.hexdigest() != checksum:
                        raise ValueError(BAD_ZIP)
            size, checksum = files[WORKER]
            if members[WORKER].file_size != size:
                raise ValueError(BAD_ZIP)
            worker = archive.read(members[WORKER])
            if not worker or hashlib.sha256(worker).hexdigest() != checksum:
                raise ValueError(BAD_ZIP)
            return worker


def _matching_file(path, size, checksum):
    try:
        with path.open('rb') as stream:
            contents = stream.read(size + 1)
    except OSError:
        return None
    return contents if contents and len(contents) == size and hashlib.sha256(contents).hexdigest() == checksum else None


def require_worker(directory, source=None):
    directory = Path(directory)
    worker = directory / WORKER
    expected = version_guard.loaded_repair_manifest_digest()
    if expected is None:
        if (directory / MANIFEST).is_file():
            raise version_guard.VersionMismatch(version_guard.RESTART_MESSAGE)
        if source is None and (directory.parent / 'scripts/build_release.py').is_file():
            # A development checkout has no generated release catalog or backup.
            try:
                if worker.read_bytes():
                    return worker
            except OSError:
                pass
            raise WorkerUnavailable('预演脚本 previs_worker.py 缺失或无法读取，请从源码恢复该文件。')
        raise WorkerUnavailable('插件的修复清单缺失或无法读取，请用完整插件 ZIP 重新安装。')
    digest = restore_worker(directory, source, expected_manifest=expected)
    version_guard.record_previs_worker_repair(digest)
    return worker


def restore_worker(directory, source=None, *, expected_manifest=None):
    directory = Path(directory)
    target = directory / WORKER
    manifest_path = directory / MANIFEST
    manifest, files = _read_manifest(manifest_path)
    if expected_manifest is not None and hashlib.sha256(manifest).hexdigest() != expected_manifest:
        raise version_guard.VersionMismatch(version_guard.RESTART_MESSAGE)
    size, checksum = files[WORKER]
    # A healthy, pinned installation can be read through a redirected profile.
    # A repair still requires a real, non-linked destination for all writes.
    if source is None and _matching_file(target, size, checksum) is not None:
        return checksum
    try:
        no_links(target)
        no_links(manifest_path)
        if source is None:
            no_links(directory / BACKUP)
    except ValueError as exc:
        raise WorkerUnavailable('修复目录含链接或目录联接。请在 Blender 的实际扩展目录重新安装完整插件 ZIP。') from exc
    if source is None:
        worker = _matching_file(directory / BACKUP, size, checksum)
        if worker is None:
            raise BundledBackupUnavailable('预演脚本和内置备份均不可用。请点击「检测并修复」并选择本版完整插件 ZIP。')
    else:
        source = Path(source)
        if source.suffix.lower() != '.zip':
            raise ValueError(BAD_ZIP)
        try:
            worker = _verified_worker(source, manifest, files)
        except (OSError, zipfile.BadZipFile, KeyError, RuntimeError, EOFError, zlib.error) as exc:
            raise ValueError(BAD_ZIP) from exc

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.previs-worker-', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(worker)
        os.replace(temporary, no_links(target))
    except OSError as exc:
        raise ValueError('无法写入插件目录，请检查写入权限或安全软件。') from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return checksum
