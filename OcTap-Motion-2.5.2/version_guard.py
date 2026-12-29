"""Bind each submitted job to the exact add-on code loaded by its parent."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import re
import time

RESTART_MESSAGE = '插件已更新，请保存并重开 Blender'
ROOT = Path(__file__).resolve().parent
PREVIS_WORKER = 'previs_worker.py'
REPAIR_MANIFEST = 'previs_repair_manifest.json'


class VersionMismatch(RuntimeError):
    pass


def disk_stamp(root=None, *, loading=False):
    root = Path(root or ROOT)
    manifest = (root/'blender_manifest.toml').read_text(encoding='utf-8-sig')
    match = re.search(r'^version\s*=\s*"([^"]+)"', manifest, re.M)
    if not match:
        raise VersionMismatch(RESTART_MESSAGE)
    # Include adapters/helpers as well as entrypoints: a worker must not combine
    # old scene semantics with newly installed conversion code.
    files = sorted(root.glob('*.py')) + [root/'blender_manifest.toml']
    for name in ('soma30_reference.json', 'kimodo_author.json', REPAIR_MANIFEST):
        if (root/name).is_file():files.append(root/name)
    hashes = {}
    for path in files:
        try:
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            if not loading or path.name not in (PREVIS_WORKER, REPAIR_MANIFEST):
                raise
    return {'addon_version': match.group(1), 'worker_hashes': hashes}


_LOADED = disk_stamp(loading=True)
_last_check = 0.0
_changed = False
_catalog_stat = None


def loaded_repair_manifest_digest():
    return _LOADED['worker_hashes'].get(REPAIR_MANIFEST)


def record_previs_worker_repair(verified_digest):
    # This worker is launched in a separate interpreter. A verified repair may
    # restore its hash without accepting changes to any in-process code.
    global _last_check
    _LOADED['worker_hashes'][PREVIS_WORKER] = verified_digest
    _last_check = 0.0


def restart_required(*, force=False):
    global _last_check, _changed, _catalog_stat
    now = time.monotonic()
    if force or now-_last_check >= 1.0:
        try:
            digest = loaded_repair_manifest_digest()
            if digest and not force:
                # The installed sidebar only needs to notice a replacement release.
                # Each job still verifies all loaded code before it can launch.
                catalog = ROOT / REPAIR_MANIFEST
                info = catalog.stat()
                stamp = (info.st_mtime_ns, info.st_size, info.st_ino)
                if stamp != _catalog_stat:
                    _changed = hashlib.sha256(catalog.read_bytes()).hexdigest() != digest
                    _catalog_stat = stamp
            else:
                _changed = disk_stamp() != _LOADED
        except (OSError, ValueError, VersionMismatch):
            _changed = True
            _catalog_stat = None
        _last_check = now
    return _changed


def stamp():
    if restart_required(force=True):
        raise VersionMismatch(RESTART_MESSAGE)
    return copy.deepcopy(_LOADED)


def validate(job):
    """Reject stale and unstamped submissions before any worker side effects.

    Historical result files remain readable; an old window must not launch a
    new task against replacement code. Reopening Blender supplies a new stamp.
    """
    expected = disk_stamp()
    if (not isinstance(job, dict) or job.get('addon_version') != expected['addon_version']
            or job.get('worker_hashes') != expected['worker_hashes']):
        raise VersionMismatch(RESTART_MESSAGE)
    return True


def validate_file(path):
    return validate(json.loads(Path(path).read_text(encoding='utf-8-sig')))
