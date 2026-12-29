"""Verified installation locations, independent of Blender preference saves."""
import os
from pathlib import Path

try:
    from . import data_paths, prepare
    from .mesh_asset import no_links, json_file
except ImportError:
    import data_paths, prepare
    from mesh_asset import no_links, json_file

OWNERS = {
    'base': 'image-scene-builder-runtime-v1',
    'pro': 'image-scene-builder-moge3-runtime-v1',
    'triposr': 'image-scene-builder-gen-runtime-v1',
    'hunyuan': 'image-scene-builder-hunyuan-runtime-v1',
}


def record_path():
    root = Path(os.environ['ISB_DATA_DIR']) if os.environ.get('ISB_DATA_DIR') else data_paths.legacy_root()
    return no_links(root.absolute() / 'runtime-locations.json')


def read():
    path = record_path()
    if not path.exists():
        return {}
    value = json_file(path, limit=16384)
    if value.get('schema') != 1 or not isinstance(value.get('roots'), dict):
        raise ValueError('AI 安装位置记录无效')
    roots = value['roots']
    if set(roots) - set(OWNERS):
        raise ValueError('AI 安装位置记录包含未知功能')
    for root in roots.values():
        if not isinstance(root, str) or not Path(root).is_absolute():
            raise ValueError('AI 安装位置需要绝对路径')
        no_links(Path(root))
    return roots


def identify(root):
    try:
        marker = json_file(no_links(Path(root) / '.isb-runtime.json'), limit=16384)
        return next((key for key, owner in OWNERS.items() if marker.get('owner') == owner), None)
    except (OSError, ValueError, TypeError):
        return None


def remember(roots, validate, *, replace=True):
    """Call only for explicit, successful selections; never write on shutdown."""
    accepted = {}
    for feature, root in roots.items():
        path = no_links(Path(root).absolute())
        if feature not in OWNERS or identify(path) != feature or not validate(feature, str(path)):
            raise ValueError('AI 环境未通过检查，未保存安装位置')
        accepted[feature] = str(path)
    destination = record_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with prepare._prepare_lock(destination.parent):
        current = read()
        for feature, root in accepted.items():
            if replace or feature not in current:
                current[feature] = root
        data_paths.atomic_json(destination, dict(schema=1, roots=current))
    return current


def recover(configured, parents, validate):
    """Recorded choices win; inspect only immediate children of known locations."""
    saved = read()
    result = dict(saved)
    candidates = {key: set() for key in OWNERS}
    for feature, root in configured.items():
        if feature not in result and root and identify(root) == feature and validate(feature, root):
            result[feature] = str(Path(root).absolute())
    for parent in sorted({str(Path(p).absolute()) for p in parents if p}):
        try:
            directory = no_links(Path(parent))
            # Do not enumerate drive roots or recursively search unrelated data.
            if directory == directory.parent or not directory.is_dir():
                continue
            entries = []
            for entry in directory.iterdir():
                if len(entries) >= 128:
                    break
                entries.append(entry)
            for entry in entries:
                feature = identify(entry)
                if feature and feature not in result and validate(feature, str(entry)):
                    candidates[feature].add(str(entry.absolute()))
        except (OSError, ValueError):
            continue
    for feature, roots in candidates.items():
        if feature not in result and len(roots) == 1:
            result[feature] = roots.pop()
    # Ambiguous installations are left for an explicit choice, never guessed.
    additions = {key: value for key, value in result.items() if key not in saved}
    if additions:
        result = remember(additions, validate, replace=False)
    return result
