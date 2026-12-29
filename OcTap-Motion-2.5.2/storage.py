"""Local data paths and atomic metadata shared by workers and Blender."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import time


def data_root():
    override = os.environ.get('OCTAP_MOTION_HOME')
    root = Path(override) if override else Path(os.environ.get('LOCALAPPDATA', Path.home() / '.local' / 'share')) / 'OcTap' / 'Motion2ImgVid'
    root.mkdir(parents=True, exist_ok=True)
    return root


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
        # Windows readers/virus scanners can briefly deny replacement. Retry
        # that narrow case, keeping the old target intact until atomic commit.
        delays = (.02, .04, .08, .16, .2)
        for attempt in range(len(delays) + 1):
            try:
                os.replace(name, path)
                break
            except PermissionError as exc:
                if getattr(exc, 'winerror', None) not in {5, 32, 33} or attempt == len(delays):
                    raise
                time.sleep(delays[attempt])
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def _library_location(value, abspath):
    if value:
        try:
            return Path(abspath(str(value)) if abspath else value).expanduser().resolve()
        except (OSError, TypeError, ValueError):
            return None


def relocation_roots(marker):
    if not isinstance(marker, dict):
        return []
    roots = marker.get('previous_roots')
    return [p for p in [*(roots if isinstance(roots, list) else []), marker.get('from')] if isinstance(p,str) and p]


def rebased_download(folder, old, new, *, abspath=None):
    source = _library_location(old, abspath)
    target = _library_location(new, abspath)
    downloads = _library_location(folder, abspath)
    if source and target and downloads and downloads.is_relative_to(source):
        return str(target / downloads.relative_to(source))


def record_library_relocation(values, old, new, *, abspath=None):
    """Record an explicit library switch for other Blender profiles and the install worker."""
    source, target = _library_location(old, abspath), _library_location(new, abspath)
    if not source or not target or source == target:
        return
    downloads = rebased_download(values.get('download_folder'), old, new, abspath=abspath)
    if downloads is not None:
        values['download_folder'] = downloads
    marker = values.get('library_relocation')
    roots = relocation_roots(marker) if isinstance(marker,dict) and _library_location(marker.get('to'),abspath)==source else []
    aliases = {}
    for item in [*roots, str(old)]:
        location = _library_location(item, abspath)
        if location and location != target:
            aliases.setdefault(location, item)
    values['library_relocation'] = {'from':str(old),'to':str(new),'previous_roots':list(aliases.values())}


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
