"""Validated resource catalog and function-selected offline package discovery."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import stat
import zipfile

try:
    from .mesh_asset import no_links
    from .generate_bundle import _file_path, _relative
except ImportError:
    from mesh_asset import no_links
    from generate_bundle import _file_path, _relative

CATALOG = 'component-catalog.json'
PART = 'component-package.json'
INSTALLED = 'components-installed.json'
FORMAT = 'octap-resource-components-v1'
PART_FORMAT = 'octap-resource-part-v1'
SUPPLEMENT_FORMAT = 'octap-resource-supplement-v1'
# Frozen public compact, historical split, and internal upgrade indexes.
RELEASE_INDEXES = frozenset({
    "647ec7489c34d6c4b541ee89d17d0e5d4b1c28899ae919c3f5aa08b5053d4f4d",
    "6cecabb7484eef41708fcf19760c8a2d5c9c31992fb22b069032ce3d664ad42b",
    "e3b0dd48135033e5359f1b333ef1a67b576a423100be1b71e274305fc2f94988",
})
MAX_JSON = 96 * 1024**2
SHA = re.compile('[0-9a-f]{64}')


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError('资源清单字段重复：' + key)
        result[key] = value
    return result


def _json(raw):
    if len(raw) > MAX_JSON: raise ValueError('资源清单过大')
    return json.loads(raw, object_pairs_hook=_unique)


def fingerprint(path):
    path = no_links(_file_path(path)); info = path.stat()
    return dict(path=str(Path(path)), size=info.st_size, mtime_ns=info.st_mtime_ns)


def unchanged(info):
    current = fingerprint(info['path'])
    if any(current[key] != info[key] for key in ('size', 'mtime_ns')):
        raise ValueError('资源包已改变，请重新选择：' + Path(info['path']).name)
    return no_links(_file_path(info['path']))


def closure(catalog, groups):
    result = set(); visiting = set()
    def visit(group):
        if group not in catalog['groups']: raise ValueError('未知资源功能：' + group)
        if group in visiting: raise ValueError('资源依赖循环：' + group)
        if group in result: return
        visiting.add(group)
        for dependency in catalog['groups'][group]['needs']: visit(dependency)
        visiting.remove(group); result.add(group)
    for group in groups: visit(group)
    return sorted(result)


def validate(catalog):
    if catalog.get('format') != FORMAT or not isinstance(catalog.get('release'), str):
        raise ValueError('资源索引版本无效')
    groups = catalog.get('groups', {})
    if not groups or set(groups) - {'TRELLIS', 'PIXAL3D', 'HUNYUAN', 'HUNYUAN_MV', 'HI3D', 'KLEIN'}:
        raise ValueError('资源索引功能无效')
    closure(catalog, groups)
    env_groups=catalog.get('env_groups',{})
    if set(env_groups)-{'env','env_hy','env_hi3d','env_klein'}: raise ValueError('运行环境目录无效')
    for env,owners in env_groups.items():
        if not owners or set(owners)-groups.keys(): raise ValueError('运行环境功能无效')
        original=catalog.get('configs',{}).get(env+'/pyvenv.cfg','')
        if not isinstance(original,str) or len(original)>65536: raise ValueError('Python配置无效')
        home=next((s.split('=',1)[1].strip() for s in original.splitlines() if s.startswith('home =')),'')
        base=home.replace('\\','/').rsplit('/',1)[-1]
        if not base or base in {'.','..'}: raise ValueError('Python配置缺少包内目录')
        _relative('python/'+base)
    if set(catalog.get('configs',{})) != {e+'/pyvenv.cfg' for e in env_groups}: raise ValueError('Python配置索引无效')
    files = catalog.get('files', [])
    if not files or len(files) > 200000: raise ValueError('资源索引文件数量无效')
    seen = set(); total = 0
    for item in files:
        name = item['path']; _relative(name)
        if name.casefold() in seen: raise ValueError('资源目标重名：' + name)
        seen.add(name.casefold())
        if (not isinstance(item['size'], int) or item['size'] < 0 or not SHA.fullmatch(item['sha256'])
                or not item['groups'] or set(item['groups']) - groups.keys()):
            raise ValueError('资源文件描述无效：' + name)
        total += item['size']
        blob = catalog['blobs'].get(item['sha256'])
        if not blob or blob['size'] != item['size']: raise ValueError('资源内容索引不一致：' + name)
    if total > 256 * 1024**3: raise ValueError('资源内容超过限制')
    for sha, blob in catalog['blobs'].items():
        if not SHA.fullmatch(sha): raise ValueError('资源内容哈希无效')
        for alias in blob.get('aliases', []): _relative(alias)
        conversion = blob.get('conversion')
        if conversion:
            if not SHA.fullmatch(conversion['sha256']) or conversion['size'] <= 0:
                raise ValueError('资源转换来源无效')
            _relative(conversion['target'])
            for alias in conversion['aliases']: _relative(alias)
            if not conversion['target'].startswith('models/tencent/Hunyuan3D-2.1/hunyuan3d-paintpbr-v2-1/'):
                raise ValueError('不支持此资源转换')
        if blob['size']:
            if blob.get('member') != 'blobs/' + sha or blob.get('package') not in catalog['packages']:
                raise ValueError('资源分包索引无效')
    filenames = set()
    for key, part in catalog['packages'].items():
        name = part['file']; _relative(name)
        if '/' in name or name.casefold() in filenames: raise ValueError('资源分包文件名无效')
        filenames.add(name.casefold())
        if set(part['requests']) - groups.keys(): raise ValueError('资源分包功能无效')
        if len(part['blobs']) != len(set(part['blobs'])): raise ValueError('资源分包内容重复')
        for sha in part['blobs']:
            if sha not in catalog['blobs'] or catalog['blobs'][sha]['package'] != key:
                raise ValueError('资源分包归属错误')
    return catalog


@lru_cache(maxsize=3)
def _load(path, size, mtime_ns):
    path = no_links(_file_path(path))
    if path.suffix.lower() == '.json':
        if size > MAX_JSON: raise ValueError('资源索引过大')
        raw = path.read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            names=[entry.filename for entry in entries]
            if (names.count(CATALOG)!=1 or archive.getinfo(CATALOG).file_size>MAX_JSON
                    or (len(entries)!=1 and PART not in names)):
                raise ValueError('资源索引ZIP内容无效')
            raw = archive.read(CATALOG)
    catalog = validate(_json(raw))
    return catalog, hashlib.sha256(raw).hexdigest()


def load(path):
    info = fingerprint(path)
    return _load(info['path'], info['size'], info['mtime_ns'])


def inspect_part(path, catalog, *, digest=None):
    info = fingerprint(path)
    with zipfile.ZipFile(no_links(_file_path(path))) as archive:
        entries = archive.infolist()
        header = archive.getinfo(PART)
        if header.file_size > MAX_JSON: raise ValueError('资源分包清单过大')
        metadata = _json(archive.read(header))
        key = metadata.get('part'); expected = catalog['packages'].get(key)
        if metadata.get('format') not in {PART_FORMAT, SUPPLEMENT_FORMAT} or metadata.get('release') != catalog['release'] or not expected:
            raise ValueError('资源分包版本不匹配：' + Path(path).name)
        wanted = {sha: catalog['blobs'][sha]['size'] for sha in expected['blobs']}
        omitted = set()
        if metadata['format'] == SUPPLEMENT_FORMAT:
            if digest is not None and metadata.get('catalog_sha256') != digest:
                raise ValueError('增量包与公共组件版本不一致')
            supplied = metadata.get('blobs')
            if not isinstance(supplied, dict) or not set(supplied) <= wanted.keys():
                raise ValueError('增量包成员无效')
            omitted = wanted.keys() - supplied.keys()
            wanted = {sha: size for sha, size in wanted.items() if sha not in omitted}
        if metadata.get('blobs') != wanted or metadata.get('requests') != expected['requests']:
            raise ValueError('资源分包清单不匹配：' + Path(path).name)
        names = [entry.filename for entry in entries]
        allowed={PART} | {'blobs/' + sha for sha in wanted}
        if CATALOG in names:
            if archive.getinfo(CATALOG).file_size>MAX_JSON:
                raise ValueError('资源包内索引过大')
            raw=archive.read(CATALOG)
            if (digest is None or hashlib.sha256(raw).hexdigest()!=digest) and _json(raw)!=catalog:
                raise ValueError('资源包内索引不一致')
            allowed.add(CATALOG)
        if len(names) != len(set(n.casefold() for n in names)) or set(names) != allowed:
            raise ValueError('资源分包成员不匹配：' + Path(path).name)
        for entry in entries:
            _relative(entry.filename)
            if entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
                raise ValueError('资源分包包含不支持的文件')
            if entry.filename not in {PART,CATALOG} and entry.file_size != wanted[entry.filename[6:]]:
                raise ValueError('资源分包文件大小不符')
    return dict(info, part=key, release=catalog['release'], omitted=sorted(omitted))


def discover(paths):
    """None for legacy-only folders; compact bundle descriptor otherwise."""
    indexes = []; parts = []; legacy = []
    for path in paths:
        try:
            with zipfile.ZipFile(no_links(_file_path(path))) as archive:
                names = set(archive.namelist())
        except (OSError,zipfile.BadZipFile):
            legacy.append(str(path));continue # Main scanner reports malformed unrelated archives.
        if CATALOG in names: indexes.append(path)
        if PART in names: parts.append(path)
        if not {CATALOG,PART}.intersection(names): legacy.append(str(path))
    if not indexes:
        if parts: raise ValueError('缺少公共组件包（旧版为资源索引ZIP），请与功能包放在同一文件夹')
        return None
    if len(indexes) != 1: raise ValueError('请只保留一份 Generate3D 资源索引')
    catalog, digest = load(indexes[0]); supplied = {}; requests = set()
    for path in parts:
        info = inspect_part(path, catalog, digest=digest)
        if info['part'] in supplied: raise ValueError('同一资源分包重复，请保留一份：' + Path(path).name)
        supplied[info['part']] = info
        requests.update(catalog['packages'][info['part']]['requests'])
    if not requests: raise ValueError('请加入要安装的功能包，再选择此文件夹')
    groups = closure(catalog, requests)
    files = selected_files(catalog, groups)
    return dict(feature='generate', kind='components', **fingerprint(indexes[0]),
                manifest_sha256=digest, release=catalog['release'], parts=supplied,
                groups=groups, legacy_archives=legacy, required_bytes=sum(f['size'] for f in files) + 512 * 1024**2)


def selected_files(catalog, groups):
    groups = set(closure(catalog, groups))
    return [f for f in catalog['files'] if groups.intersection(f['groups'])]


def installed_groups(root):
    path = no_links(_file_path(Path(root) / INSTALLED))
    if not path.is_file(): return []
    if path.stat().st_size > 65536: raise ValueError('已安装资源记录过大')
    value = _json(path.read_bytes())
    if value.get('status') != 'PASS' or not isinstance(value.get('groups'), list):
        raise ValueError('已安装资源记录无效')
    return value['groups']


def required_paths(catalog, groups):
    groups = set(closure(catalog, groups)); result = set()
    for env, owners in catalog['env_groups'].items():
        if groups.intersection(owners): result.update({env + '/pyvenv.cfg', env + '/Scripts/python.exe'})
    mapping = dict(TRELLIS=('INSTALLED', 'engine/generate.py'), PIXAL3D=('INSTALLED', 'engine/generate.py'),
                   HUNYUAN=('INSTALLED_HY', 'engine_hy/generate_hy.py'), HI3D=('INSTALLED_HI3D', 'engine_hi3d/hi3d_server.py'),
                   KLEIN=('INSTALLED_KLEIN',))
    for group in groups: result.update(mapping.get(group, ()))
    return result


def verify_root(root):
    root = no_links(_file_path(root)); groups = installed_groups(root)
    if not groups: raise ValueError('尚未安装功能资源')
    catalog, _ = load(root / CATALOG)
    marker=_json((root / INSTALLED).read_bytes())
    if marker.get('release')!=catalog['release']: raise ValueError('已安装资源索引版本不一致')
    for name in required_paths(catalog, groups):
        if not no_links(root / name).is_file(): raise ValueError('功能资源缺少：' + name)
    for env, owners in catalog['env_groups'].items():
        if not set(groups).intersection(owners): continue
        cfg = (root / env / 'pyvenv.cfg').read_text('utf8')
        home = next((s.split('=', 1)[1].strip() for s in cfg.splitlines() if s.startswith('home =')), '')
        base = home.replace('\\', '/').rstrip('/').rsplit('/', 1)[-1]
        if not base or not no_links(root / 'python' / base / 'python.exe').is_file():
            raise ValueError('功能资源缺少包内Python：' + env)
    return str(root)
