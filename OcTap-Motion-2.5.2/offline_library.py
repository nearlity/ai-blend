"""Distinguish a usable personal library from the contents of an explicitly selected 04 package."""
from pathlib import Path
import hashlib
import json
import stat

try:
    from . import offline_packages as packages
    from .native_blend import is_blend
    from .storage import file_hash, read_json
except ImportError:
    import offline_packages as packages
    from native_blend import is_blend
    from storage import file_hash, read_json


def indexed(root):
    index = read_json(root / '.octap/index.json')
    if isinstance(index, dict) and index.get('version') == 1 and isinstance(index.get('assets'), dict):
        return index['assets']
    return {}


def has_library_records(root):
    if indexed(root):
        return True
    catalog = read_json(root / '.octap/characters.json')
    if isinstance(catalog, dict) and catalog.get('characters'):
        return True
    return next((root / '_trash').glob('*/record.json'), None) is not None


_samples = {}


def _playable(native, motion):
    return (native.suffix.lower() == '.blend' and is_blend(native)
            and (motion / 'motion.json').is_file() and (motion / 'motion.npz').is_file())


def has_actions(root, *, mixamo=False):
    """Small UI check. A custom path or an index with stale rows is insufficient."""
    try:
        info = (root / '.octap/index.json').stat()
    except OSError:
        return False
    key = (root, mixamo)
    stamp = (info.st_ino, info.st_size, info.st_mtime_ns)
    sample = _samples.get(key)
    if sample and sample[0] == stamp:
        if len(sample) == 1:
            return False
        if _playable(*sample[1:]):
            return True
    candidate = False
    for row in indexed(root).values():
        if not isinstance(row, dict) or (mixamo and row.get('source') != 'mixamo'):
            continue
        candidate = True
        try:
            native = root / packages.relative(row.get('asset_path'))
            motion = root / packages.relative(row.get('motion_path'))
            if _playable(native, motion):
                if len(_samples) >= 8:
                    _samples.clear()
                _samples[key] = (stamp, native, motion)
                return True
        except (OSError, ValueError):
            continue
    if not candidate:
        if len(_samples) >= 8:
            _samples.clear()
        _samples[key] = (stamp,)
    return False


def _trashed(root, missing):
    """Only deliberate, recoverable deletions count as local library edits."""
    rows = {}
    if missing:
        for path in (root / '_trash').glob('*/record.json'):
            data = read_json(path)
            if (isinstance(data, dict) and data.get('id') in missing
                    and path.parent.name.startswith(str(data['id'])[:8] + '-')
                    and is_blend(path.parent / 'asset.blend.trash')):
                rows[data['id']] = data
    return rows


def matches(root, package, *, cancelled, progress):
    """Check the selected library against live assets; allow favorites, renames and the recycle bin."""
    active = indexed(root)
    if not active:
        return False
    with packages.open_archive(package['path'], package.get('member')) as archive:
        manifest = {row['path']: row for row in package['files']}

        def document(name):
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != manifest[name]['sha256']:
                raise packages.PackageError('动作库资源损坏：' + name)
            return json.loads(raw)

        original = document('.octap/index.json')['assets']
        if not original:
            return False
        if '.octap/characters.json' in manifest:
            promised = document('.octap/characters.json')['characters']
            info = read_json(root / '.octap/characters.json')
            characters = info.get('characters') if isinstance(info, dict) else None
            if not isinstance(characters, dict) or not promised.keys() <= characters.keys():
                return False
            for key, reference in promised.items():
                row = characters[key]
                if not isinstance(row, dict) or row.get('native_asset_path') != reference.get('native_asset_path'):
                    return False
    missing = original.keys() - active.keys()
    deleted = _trashed(root, missing)
    if missing != deleted.keys():
        return False
    # Paths and byte sizes in the package were approved by the trusted manifest.
    # Metadata for favorites and tags, and the category definitions, can grow locally.
    mutable = {'.octap/index.json', '.octap/characters.json', '.octap/source-catalog.json', 'Assets/blender_assets.cats.txt'}
    omitted, renamed, edited = set(), {}, {}
    for key, reference in original.items():
        record = deleted.get(key) if key in missing else active[key]
        if not isinstance(record, dict) or record.get('id') != key:
            return False
        native = reference['asset_path']
        if record.get('asset_path') != native or record.get('motion_path') != reference['motion_path']:
            return False
        metadata = '.octap/records/' + key + '.json'
        if key in deleted:
            omitted.update((native, metadata))
        else:
            if record != reference:
                edited[metadata] = key
            if record.get('blend_sha256') != reference.get('blend_sha256'):
                renamed[native] = record.get('blend_sha256')
    immutable = []
    checked_dirs = set()
    for entry in package['files']:
        name = entry['path']
        if name in omitted:
            continue
        if name not in mutable and name not in renamed and name not in edited:
            immutable.append(entry)
            continue
        path = root / name
        if path.parent not in checked_dirs:
            packages.no_links(path.parent)
            checked_dirs.add(path.parent)
        try:
            info = path.stat(follow_symlinks=False)
        except OSError:
            return False
        if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            return False
        if name in edited:
            if read_json(path) != active[edited[name]]:
                return False
        elif name in mutable:
            if info.st_size == 0:
                return False
        elif name in renamed:
            if not is_blend(path) or file_hash(path) != renamed[name]:
                return False
    try:
        from .offline_reuse import valid_payload
    except ImportError:
        from offline_reuse import valid_payload
    return valid_payload('library', root, dict(package, files=immutable), cancelled=cancelled, progress=progress)
