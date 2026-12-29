"""Verify supplied package files before reusing an existing offline installation."""
import hashlib
from pathlib import Path
import stat

try:
    from . import offline_packages
    from .storage import atomic_json, data_root, read_json
except ImportError:
    import offline_packages
    from storage import atomic_json, data_root, read_json


def valid_payload(feature, path, package, *, cancelled=None, progress=None):
    """Reuse hashes checked in this profile only while the same file remains unchanged."""
    root = offline_packages.no_links(path)
    identity = hashlib.sha256(str(root).casefold().encode('utf8')).hexdigest()[:24]
    cache = data_root() / 'offline' / 'reuse-checks' / feature / (package['manifest_sha256'] + '-' + identity + '.json')
    previous = read_json(cache, {}) or {}
    if not isinstance(previous, dict):
        previous = {}
    stamps = {}
    directories = set()
    for row in package['files']:
        if cancelled and cancelled():
            raise InterruptedError('已取消资源校验')
        name = row['path']  # Already normalized and validated in the trusted package manifest.
        target = root / name
        if target.parent not in directories:
            offline_packages.no_links(target.parent)
            directories.add(target.parent)
        try:
            info = target.lstat()
            if (not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
                    or info.st_size != row['bytes']):
                return False
            stamp = [info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
            if previous.get(name) != stamp:
                if progress:
                    progress(name)
                digest = hashlib.sha256()
                with target.open('rb') as source:
                    while block := source.read(4 * 1024**2):
                        if cancelled and cancelled():
                            raise InterruptedError('已取消资源校验')
                        digest.update(block)
                if digest.hexdigest() != row['sha256']:
                    return False
            stamps[name] = stamp
        except (FileNotFoundError, NotADirectoryError):
            return False
    if previous != stamps:
        atomic_json(cache, stamps)
    return True
