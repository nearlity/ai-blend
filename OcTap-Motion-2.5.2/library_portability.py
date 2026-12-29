"""Portable library metadata, character paths and verified library merging.

Only explicit initialize/register/copy calls write files. Reading and resolving
never changes settings, Blender preferences, source libraries or AI runtimes.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import uuid

from .storage import atomic_json, file_hash

SCHEMA = 1
MANIFEST = '.octap/library.json'
CHARACTERS = '.octap/characters.json'


def _now():
    return datetime.now(timezone.utc).isoformat()


def _root(value):
    path = Path(value).expanduser()
    if not path.is_absolute() or path.is_symlink():
        raise ValueError('资源库必须使用真实的绝对目录')
    return path.resolve()


def inside(root, relative):
    """Resolve a persisted relative path without accepting drive/parent escapes."""
    base = _root(root)
    text = str(relative).replace('\\', '/')
    parts = PurePosixPath(text).parts
    if not text or ':' in text or '\x00' in text or text.startswith('/') or '..' in parts:
        raise ValueError('资源库路径越界')
    path = (base / Path(*parts)).resolve()
    if path == base or base not in path.parents:
        raise ValueError('资源库路径越界')
    return path


def relative_path(root, path):
    base = _root(root)
    value = Path(path).expanduser()
    resolved = value.resolve() if value.is_absolute() else inside(base, value)
    if resolved == base or base not in resolved.parents:
        raise ValueError('文件不在当前资源库中')
    return resolved.relative_to(base).as_posix()


def _read(path, default):
    if not Path(path).exists():
        return default
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        raise ValueError('资源库元数据无法读取：' + str(path)) from exc


def initialize_library(root, title='OcTap Motion Library'):
    base = _root(root)
    path = inside(base, MANIFEST)
    existing = _read(path, None)
    if existing is not None:
        if not isinstance(existing, dict) or existing.get('schema_version') != SCHEMA:
            raise ValueError('不支持的资源库配置')
        return existing
    document = {'schema_version': SCHEMA, 'id': uuid.uuid4().hex,
                'title': str(title), 'created_at': _now(),
                'layout': {'characters': 'Characters', 'sources': 'Sources',
                           'custom_actions': 'Custom'},
                'collections': {'mixamo': 'Mixamo', 'imported': 'Imported',
                                'custom': 'Custom', 'video': 'Generated/Video',
                                'pose': 'Generated/Pose'}}
    atomic_json(path, document)
    return document


def _characters(root):
    document = _read(inside(root, CHARACTERS), {'schema_version': SCHEMA, 'characters': {}})
    if (not isinstance(document, dict) or document.get('schema_version') != SCHEMA
            or not isinstance(document.get('characters'), dict)):
        raise ValueError('角色目录配置损坏')
    return document


def register_character(root, character_id, path, *, title=None, category='Characters',
                       source='custom', tags=None, overwrite=False, native_collection=None):
    """Register an already copied model; adjacent textures stay with its folder."""
    base = _root(root)
    if not isinstance(character_id, str) or not character_id or any(c in character_id for c in '/\\:\x00'):
        raise ValueError('无效角色标识')
    relative = relative_path(base, path)
    model = inside(base, relative)
    if not model.is_file():
        raise ValueError('角色文件不存在')
    record = {'title': str(title or model.stem), 'path': relative,
              'sha256': file_hash(model), 'format': model.suffix.lower().lstrip('.'),
              'category': str(category), 'source': str(source),
              'tags': list(dict.fromkeys(str(tag) for tag in (tags or [])))}
    if native_collection:
        record.update(native_asset_path=relative,native_asset_sha256=record['sha256'],
                      native_collection_name=native_collection,catalog_key='Characters')
    registry = _characters(base)
    old = registry['characters'].get(character_id)
    if old is not None and old != record and not overwrite:
        raise FileExistsError('同一角色已有其他登记，未覆盖')
    registry['characters'][character_id] = record
    atomic_json(inside(base, CHARACTERS), registry)
    return dict(record, id=character_id)


def list_characters(root, query='', category=None, source=None):
    base = _root(root)
    terms = str(query).casefold().split()
    rows = []
    for identity, entry in _characters(base)['characters'].items():
        if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
            continue
        if category is not None and entry.get('category') != category:
            continue
        if source is not None and entry.get('source') != source:
            continue
        haystack = ' '.join([str(entry.get(key, '')) for key in ('title', 'category', 'source')]
                            + [str(tag) for tag in entry.get('tags', [])]).casefold()
        if not all(term in haystack for term in terms):
            continue
        try:
            path = inside(base, entry['path'])
        except ValueError:
            continue
        rows.append(dict(entry, id=identity, relative_path=entry['path'],
                         path=str(path), available=path.is_file()))
    return sorted(rows, key=lambda row: (row['title'].casefold(), row['id']))


def resolve_character(root, character_id, *, verify=True):
    base = _root(root)
    entry = _characters(base)['characters'].get(character_id)
    if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
        raise ValueError('当前资源库尚未登记此角色')
    path = inside(base, entry['path'])
    if not path.is_file():
        raise ValueError('角色文件不可用，请检查资源库路径')
    expected = entry.get('sha256', '')
    if verify and (not isinstance(expected, str) or len(expected) != 64 or file_hash(path) != expected):
        raise ValueError('角色文件已改变，请重新登记')
    return dict(entry, id=character_id, relative_path=entry['path'], path=str(path))


def _copy_plan(source, records, characters=None):
    files = {}

    def add(relative, expected=None):
        path = inside(source, relative)
        if not path.is_file():
            raise ValueError('库文件缺失：' + str(path))
        digest = file_hash(path)
        if expected and digest != expected:
            raise ValueError('库文件校验失败：' + str(path))
        key = relative_path(source, path)
        if key in files and files[key]['sha256'] != digest:
            raise ValueError('资源库文件发生变化：' + key)
        files[key] = {'path': key, 'sha256': digest, 'bytes': path.stat().st_size}

    for record in records.values():
        add(record['asset_path'], record.get('blend_sha256'))
        if record.get('source_file'):
            add(record['source_file'], record.get('source_sha256'))
        if record.get('thumbnail'):
            add(record['thumbnail'], record.get('thumbnail_sha256'))
        reference = (record.get('metadata') or {}).get('reference_video_relative')
        if reference:
            add(reference)
        if record.get('motion_path'):
            directory = inside(source, record['motion_path'])
            for filename, key in (('motion.json', 'motion_json_sha256'), ('motion.npz', 'motion_npz_sha256')):
                add((Path(record['motion_path']) / filename).as_posix(), record.get(key))
            # Preserve future sidecars as well as today's two canonical files.
            for path in directory.rglob('*'):
                if path.is_file():
                    add(relative_path(source, path))
    for record in (characters or {}).values():
        add(record['path'], record.get('sha256'))
        if record.get('native_asset_path'):
            add(record['native_asset_path'], record.get('native_asset_sha256'))
        if record.get('thumbnail'):
            add(record['thumbnail'], record.get('thumbnail_sha256'))
    return files


def _catalog_relative(manifest):
    directory = (manifest.get('layout') or {}).get('native_assets', '')
    return (str(directory).replace('\\', '/').rstrip('/') + '/' if directory else '') + 'blender_assets.cats.txt'


def _catalog_plan(source, destination, source_manifest, destination_manifest):
    # Preserve legacy base catalogs too, but all catalogs in a split-layout
    # library belong next to its native assets for Blender to discover them.
    result = []
    for relative in dict.fromkeys([_catalog_relative(source_manifest), 'blender_assets.cats.txt']):
        path = inside(source, relative)
        if path.is_file():
            target = _catalog_relative(destination_manifest)
            inside(destination, target)  # Validate manifest paths read-only.
            result.append({'path': relative, 'destination_path': target,
                           'sha256': file_hash(path), 'bytes': path.stat().st_size})
    return result


def plan_copy(source, destination, *, asset_ids=None, include_characters=None):
    """Read-only copy plan; persisted records remain relative and unmodified."""
    from .asset_library import _index
    source, destination = _root(source), _root(destination)
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('新旧资源库目录不能相同或互相包含')
    if not source.is_dir():
        raise ValueError('原资源库不存在')
    original = _index(source)
    requested = list(dict.fromkeys(asset_ids)) if asset_ids is not None else list(original['assets'])
    missing = set(requested) - set(original['assets'])
    if missing:
        raise ValueError('待复制动作不存在：' + ', '.join(sorted(missing)))
    records = {identity: original['assets'][identity] for identity in requested}
    include_characters = asset_ids is None if include_characters is None else bool(include_characters)
    source_manifest = _read(inside(source, MANIFEST), {})
    destination_manifest = _read(inside(destination, MANIFEST), {})
    if (not isinstance(source_manifest, dict) or not isinstance(destination_manifest, dict)
            or (source_manifest and source_manifest.get('schema_version') != SCHEMA)
            or (destination_manifest and destination_manifest.get('schema_version') != SCHEMA)):
        raise ValueError('不支持的资源库配置')
    # A complete copy into a fresh root keeps IDs/layout. Selected Action merges
    # retain the existing destination identity and never bring unrelated roles.
    manifest = destination_manifest or (source_manifest if include_characters else {})
    characters = _characters(source)['characters'] if include_characters else {}
    for identity, entry in characters.items():
        if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
            raise ValueError('角色目录配置损坏：' + str(identity))
    files = _copy_plan(source, records, characters)
    for relative, row in files.items():
        target = inside(destination, relative)
        if target.exists() and (not target.is_file() or file_hash(target) != row['sha256']):
            raise FileExistsError('目标已有不同文件，未覆盖：' + str(target))
    destination_index = _index(destination)
    for identity, record in records.items():
        existing = destination_index['assets'].get(identity)
        if existing is not None and existing != record:
            raise FileExistsError('目标已有修改后的同一动作，未覆盖：' + record['title'])
    destination_characters = _characters(destination)['characters']
    for identity, record in characters.items():
        existing = destination_characters.get(identity)
        if existing is not None and existing != record:
            raise FileExistsError('目标已有修改后的同一角色，未覆盖：' + str(record.get('title', identity)))
    catalogs = _catalog_plan(source, destination, source_manifest, manifest)
    return {'source': str(source), 'destination': str(destination), 'records': records,
            'characters': characters, 'manifest': manifest, 'catalogs': catalogs,
            'files': list(files.values()), 'bytes': sum(row['bytes'] for row in files.values())
                                                  + sum(row['bytes'] for row in catalogs)}


def _copy_file(source, destination, digest):
    if destination.is_file() and file_hash(destination) == digest:
        return False
    if destination.exists():
        raise FileExistsError('目标文件已变化，未覆盖：' + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + '.', suffix='.copying', dir=destination.parent)
    os.close(fd)
    try:
        shutil.copy2(source, temporary)
        if file_hash(temporary) != digest:
            raise ValueError('复制内容校验失败：' + str(source))
        # Never replace an unknown file created after preflight.
        if destination.exists():
            if destination.is_file() and file_hash(destination) == digest:
                return False
            raise FileExistsError('目标文件已变化，未覆盖：' + str(destination))
        os.rename(temporary, destination)
        return True
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def _merge_catalogs(source, destination, catalogs):
    for row in catalogs:
        old_path, path = inside(source, row['path']), inside(destination, row['destination_path'])
        if file_hash(old_path) != row['sha256']:
            raise ValueError('原库分类在复制期间发生变化')
        _merge_catalog_file(old_path, path)


def _merge_catalog_file(old_path, path):
    if not old_path.is_file():
        return
    if not path.exists():
        _copy_file(old_path, path, file_hash(old_path))
        return
    old = path.read_text(encoding='utf-8-sig')
    known = {line.split(':', 1)[0] for line in old.splitlines() if ':' in line and not line.startswith('#')}
    additions = [line for line in old_path.read_text(encoding='utf-8-sig').splitlines()
                 if ':' in line and not line.startswith('#') and line.split(':', 1)[0] not in known]
    if additions:
        with path.open('a', encoding='utf-8', newline='\n') as handle:
            if old and not old.endswith('\n'):
                handle.write('\n')
            handle.write('\n'.join(additions) + '\n')


def copy_library(source, destination, *, asset_ids=None, title='OcTap Motion Library',
                 include_characters=None):
    """Merge verified Actions and optionally roles without modifying the source.

    A failed payload copy publishes no new index. Verified payloads left behind
    are reusable on retry. Existing destination Actions and metadata win safely.
    External reference videos/review folders are provenance, not copied payloads.
    Whole-library copies include role sources/native assets/previews by default;
    explicit selected-Action copies remain Action-only unless requested otherwise.
    """
    from .asset_library import _index, _lock
    plan = plan_copy(source, destination, asset_ids=asset_ids, include_characters=include_characters)
    source, destination = Path(plan['source']), Path(plan['destination'])
    copied = 0
    with _lock(destination):
        index = _index(destination)
        for identity, record in plan['records'].items():
            if identity in index['assets'] and index['assets'][identity] != record:
                raise FileExistsError('目标动作在复制期间发生变化，未覆盖')
        characters = _characters(destination)
        for identity, record in plan['characters'].items():
            if identity in characters['characters'] and characters['characters'][identity] != record:
                raise FileExistsError('目标角色在复制期间发生变化，未覆盖')
        for row in plan['files']:
            copied += _copy_file(inside(source, row['path']), inside(destination, row['path']), row['sha256'])
        _merge_catalogs(source, destination, plan['catalogs'])
        if plan['characters']:
            characters['characters'].update(plan['characters'])
            atomic_json(inside(destination, CHARACTERS), characters)
        for identity, record in plan['records'].items():
            atomic_json(inside(destination, '.octap/records/' + identity + '.json'), record)
        index['assets'].update(plan['records'])
        index['updated_at'] = _now()
        atomic_json(inside(destination, '.octap/index.json'), index)
        if plan['manifest'] and not inside(destination, MANIFEST).exists():
            atomic_json(inside(destination, MANIFEST), plan['manifest'])
        else:
            initialize_library(destination, title=title)
    return {'source': str(source), 'destination': str(destination),
            'copied_files': copied, 'verified_files': len(plan['files']),
            'copied_asset_ids': list(plan['records']), 'total_assets': len(index['assets']),
            'copied_character_ids': list(plan['characters']), 'total_characters': len(characters['characters']),
            'bytes': plan['bytes'], 'source_modified': False}
