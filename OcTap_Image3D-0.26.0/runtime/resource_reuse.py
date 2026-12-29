"""Find verified-content candidates in legacy ZIPs and explicitly chosen roots."""
from collections import defaultdict, deque
import os
from pathlib import Path
import stat
import zipfile

try:
    from . import resource_components as components
except ImportError:
    import resource_components as components

SKIP = {'models', 'hf-cache', 'env', 'env_hy', 'env_hi3d', 'env_klein', 'venv', '.venv', 'python',
        'source', 'sources', 'site-packages', 'cache', 'downloads', 'logs', 'backups', 'node_modules'}


def legacy_records(archive):
    """Only manifests of known package layouts; no embedded code is executed."""
    names = set(archive.namelist())
    def read(name):
        if archive.getinfo(name).file_size > components.MAX_JSON: raise ValueError('旧资源清单过大')
        return components._json(archive.read(name))
    if 'optional-bundle.json' in names:
        value = read('optional-bundle.json')
        if value.get('format') != 'isb-optional-runtime-v1': return {}
        prefix = value['folder'] + '/'; components._relative(prefix.rstrip('/'))
        return {prefix + name: spec for name, spec in value['files'].items()}
    if 'resource-manifest.json' in names:
        value = read('resource-manifest.json')
        if value.get('schema') != 1: return {}
        return {item['path']: item for item in value['files']}
    if 'manifest.json' in names:
        value = read('manifest.json')
        if not str(value.get('format', '')).startswith(('isb-', 'image-scene-builder')): return {}
        if 'artifacts' in value: return value['artifacts']
        result = {'wheels/' + row['file']: row for row in value.get('wheels', [])}
        for row in value.get('models', {}).values():
            if row: result[row['file']] = row
        if value.get('python_runtime'):
            row = value['python_runtime']; result[row['file']] = row
        return result
    name = next((n for n in names if n.endswith('/文件校验.json')), None)
    if name:
        value = read(name)
        prefix = name.rsplit('/', 1)[0] + '/'
        return {prefix + row['path']: row for row in value['files']}
    return {}


def folders(roots, *, limit=192, depth_limit=4):
    seen = set(); result = []; queue = deque()
    for value in roots:
        if not value: continue
        path = components.no_links(components._file_path(value))
        if path == path.parent: raise ValueError('旧资源识别需要具体文件夹')
        if path.is_dir(): queue.append((path, 0))
    while queue and len(seen) < limit:
        root, depth = queue.popleft()
        key = str(root).casefold()
        if key in seen: continue
        seen.add(key); result.append(root)
        if depth >= depth_limit: continue
        try:
            with os.scandir(root) as entries:
                for i, entry in enumerate(entries):
                    if i >= 512: break
                    if entry.name.startswith('.') or entry.name.lower() in SKIP: continue
                    if entry.is_dir(follow_symlinks=False):
                        try: child = components.no_links(Path(entry.path))
                        except ValueError: continue
                        queue.append((child, depth + 1))
        except OSError: continue
    return result


def index(catalog, files, archives, roots, *, progress=lambda **kw: None, cancel=lambda: False):
    wanted = {f['sha256']: catalog['blobs'][f['sha256']] for f in files}
    for blob in list(wanted.values()):
        if blob.get('conversion'):
            c = blob['conversion']; wanted.setdefault(c['sha256'], c)
    candidates = defaultdict(list); problems = []
    for value in archives:
        if cancel(): raise InterruptedError('已取消资源识别')
        path = components.no_links(components._file_path(value))
        progress(detail='识别已有离线包', file=path.name)
        try:
            info = components.fingerprint(path)
            with zipfile.ZipFile(path) as archive:
                records = legacy_records(archive)
                for name, spec in records.items():
                    sha = spec.get('sha256')
                    if sha not in wanted or spec.get('size') != wanted[sha]['size']: continue
                    components._relative(name)
                    entry = archive.getinfo(name)
                    if (entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1
                            or entry.file_size != spec['size']):
                        raise ValueError('旧资源成员无效：' + name)
                    candidates[sha].append(dict(kind='legacy_zip', archive=info, member=name))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            problems.append(dict(path=str(path), reason=str(exc)))
    locations = folders(roots)
    # A previously installed native or optional manifest indexes smaller files
    # without a recursive walk through every Python environment.
    for root in locations:
        if cancel(): raise InterruptedError('已取消资源识别')
        progress(detail='识别已有资源目录', file=str(root))
        for manifest in ('resource-manifest.json', 'optional-bundle.json'):
            path = components.no_links(root / manifest)
            if not path.is_file(): continue
            try:
                if path.stat().st_size > components.MAX_JSON: continue
                value = components._json(path.read_bytes())
                records = value.get('files', {})
                if isinstance(records, list): records = {r['path']: r for r in records}
                for name, spec in records.items():
                    sha = spec.get('sha256')
                    if sha not in wanted or spec.get('size') != wanted[sha]['size']: continue
                    components._relative(name)
                    target = components.no_links(root / name)
                    if target.is_file() and target.stat().st_size == spec['size']:
                        candidates[sha].append(dict(kind='existing_file', file=components.fingerprint(target)))
            except (OSError, ValueError, KeyError, TypeError): continue
    for sha, spec in wanted.items():
        if cancel(): raise InterruptedError('已取消资源识别')
        if not spec['size']: continue
        for relative in spec.get('aliases', []):
            for root in locations:
                try:
                    path = components.no_links(root / relative)
                    if path.is_file() and path.stat().st_size == spec['size']:
                        locator = dict(kind='existing_file', file=components.fingerprint(path))
                        if locator not in candidates[sha]: candidates[sha].insert(0, locator)
                except (OSError, ValueError): continue
    return dict(candidates=dict(candidates), ignored_archives=problems, roots=[str(p) for p in locations])


class Readers:
    """One archive handle per source, closed at the end of an installation."""
    def __init__(self): self.archives = {}; self.identities = {}
    def open(self, locator):
        if locator['kind'] == 'existing_file':
            return components.unchanged(locator['file']).open('rb')
        info = locator['archive']; key = info['path']
        if key not in self.archives:
            self.archives[key] = zipfile.ZipFile(components.unchanged(info))
            self.identities[key] = info
        return self.archives[key].open(locator['member'])
    def verify_unchanged(self):
        for info in self.identities.values(): components.unchanged(info)
    def close(self):
        for archive in self.archives.values(): archive.close()
        self.archives.clear()
