"""Pinned Windows multi-view environment; preparation is always explicit."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

try:
    from . import prepare as common, gen_prepare as shared
except ImportError:
    import prepare as common
    import gen_prepare as shared

HERE = Path(__file__).resolve().parent
OWNER = 'image-scene-builder-hunyuan-runtime-v1'
BUNDLE_FORMAT = 'isb-hunyuan-runtime-bundle-1'
PROVIDER = 'PyTorchCUDA'
_VERIFIED = {}


def catalog():
    return common._read_json(HERE / 'hunyuan_catalog.json', limit=262144)


def catalog_for_root(root=None):
    data = catalog()
    values = data, common._sha256(HERE/'hunyuan_catalog.json'), common._sha256(HERE/'hunyuan_requirements.lock')
    if root is not None and (Path(root)/'.isb-runtime.json').exists():
        if shared._read(Path(root)/'.isb-runtime.json') != _marker(values):
            raise ValueError('目标不是当前多图独立环境')
    return values


def _marker(values):
    return dict(schema_version=1, owner=OWNER, catalog_sha256=values[1], requirements_sha256=values[2])


def artifacts(data=None):
    data = data or catalog()
    yield 'python/'+data['python_runtime']['filename'], data['python_runtime']
    for spec in data['dependencies']: yield 'wheels/'+spec['wheel'], spec
    yield 'sources/'+data['vendor']['filename'], data['vendor']
    for name, spec in data['source_files'].items(): yield data['source_root']+'/'+name, spec
    for spec in data['resources']: yield spec['path'], spec


def python_path(root):
    return Path(root)/'venv/Scripts/python.exe'


def _versions(data):
    return dict([(d['name'],d['version']) for d in data['dependencies']] + [(data['vendor']['name'],data['vendor']['version'])])


def _installed(root, data):
    for name, spec in data['python_runtime']['required_files'].items(): yield root/'python'/str(shared._relative(name)), spec
    for name, spec in data['source_files'].items(): yield root/data['source_root']/str(shared._relative(name)), spec
    for spec in data['resources']: yield root/str(shared._relative(spec['path'])), spec


def _check(path, spec, full=False, cancel=lambda:False):
    shared._check_file(path, spec)
    key = (str(path), tuple(common._file_identity(path).values()), spec['sha256'])
    if full or key not in _VERIFIED:
        shared._check_file(path, spec, full=True, cancel=cancel)
        _VERIFIED[key] = True


def _probe(root, data, progress=lambda *_:None, cancel=lambda:False):
    names = list(_versions(data))
    code = ("import sys,json,importlib.metadata as m,torch,torchvision,diffusers,transformers,"
            "pymeshlab,skimage,cv2,omegaconf; "
            f"print(json.dumps({{'versions':{{n:m.version(n) for n in {names!r}}},"
            "'python_version':sys.version,'cuda_build':torch.version.cuda,'prefix':sys.prefix}))")
    output = shared._run(root,[python_path(root),'-I','-B','-c',code],progress,cancel,'import_check',180)
    result = json.loads(output.strip().splitlines()[-1])
    if (result['versions'] != _versions(data) or result['cuda_build'] != data['cuda']
            or Path(result['prefix']).resolve() != (root/'venv').resolve()):
        raise ValueError('多图依赖与锁文件不一致')
    return result


def verify_runtime(root, full=False, depth_model='generate', metadata_only=False):
    if depth_model not in ('generate','hunyuan','hunyuan3d-2mv'): raise ValueError('未知多图模型')
    root = Path(root).absolute(); shared._no_links(root)
    values = catalog_for_root(root); data = values[0]; marker = _marker(values)
    if shared._read(root/'.isb-runtime.json') != marker: raise ValueError('多图环境未准备')
    state = shared._read(root/'environment.json')
    if (state.get('versions') != _versions(data) or state.get('catalog_sha256') != values[1]
            or state.get('requirements_sha256') != values[2]): raise ValueError('多图环境记录不匹配')
    shared._venv_config(root)
    shared._no_links(python_path(root))
    if not python_path(root).is_file(): raise ValueError('缺少多图 Python')
    for path, spec in _installed(root,data):
        if metadata_only and not full:shared._check_file(path,spec)
        else:_check(path,spec,full=full)
    if full: _probe(root,data)
    model = data['model']
    return dict(ready=True, runtime_root=str(root), python=str(python_path(root)), backend='hunyuan',
        model_id=model['id'], model_revision=model['revision'], model_sha256=model['sha256'],
        model_path=str(root/model['path']), config_path=str(root/data['resources'][1]['path']),
        source_paths=[str(root/data['source_root'])], source_revision=data['source_revision'],
        versions=state['versions'], provider=PROVIDER, catalog_sha256=values[1], requirements_sha256=values[2])


def metadata_status(root):
    root = Path(root).absolute(); issues=[]
    try:
        shared._no_links(root)
        values = catalog_for_root(root); data=values[0]
        if shared._read(root/'.isb-runtime.json') != _marker(values): raise ValueError('多图环境未准备')
        state = shared._read(root/'environment.json')
        if (state.get('catalog_sha256') != values[1] or state.get('requirements_sha256') != values[2]
                or state.get('versions') != _versions(data)): raise ValueError('多图依赖记录不匹配')
        shared._venv_config(root)
        if not python_path(root).is_file(): raise ValueError('缺少多图 Python')
        for path,spec in _installed(root,data): shared._check_file(path,spec)
        try:
            from . import hunyuan21_shape
        except ImportError:
            import hunyuan21_shape
        hunyuan21_shape.configuration(root)
    except (OSError,ValueError,RuntimeError,KeyError) as exc: issues.append(str(exc))
    state = 'installed' if not issues else 'invalid' if (root/'.isb-runtime.json').exists() else 'missing'
    return dict(runtime_root=str(root),python=str(python_path(root)),provider=PROVIDER,backend='hunyuan',
        scan_kind='metadata_and_file_size',depth=dict(state=state,installed=not issues,verified=False,
        issues=issues,label='已安装' if not issues else '需检查' if state=='invalid' else '未安装',verified_at=None))


def bundle_manifest():
    data,cat_hash,lock_hash=catalog_for_root()
    return dict(format=BUNDLE_FORMAT,catalog_sha256=cat_hash,requirements_sha256=lock_hash,
        artifacts={name:dict(size=s['size'],sha256=s['sha256']) for name,s in artifacts(data)})


def is_hunyuan_bundle(path):
    shared._no_links(path)
    with zipfile.ZipFile(path) as archive: return shared._zip_manifest(archive).get('format')==BUNDLE_FORMAT


def _validate_bundle(archive):
    expected = bundle_manifest()
    if (shared._zip_manifest(archive)!=expected or len(archive.namelist())!=len(expected['artifacts'])+1
            or set(archive.namelist())!=set(expected['artifacts'])|{'manifest.json'}):
        raise ValueError('多图离线包清单不匹配')
    import stat
    for name,spec in expected['artifacts'].items():
        shared._relative(name)
        entry=archive.getinfo(name)
        if entry.file_size!=spec['size'] or stat.S_ISLNK(entry.external_attr>>16):
            raise ValueError('多图离线包成员大小或类型错误')


def _obtain(root, name, spec, archive, allow_network, progress, cancel):
    destination = root/name if name.startswith(('models/','sources/hunyuan/')) else root/'downloads'/name
    shared._no_links(destination)
    if destination.is_file():
        _check(destination,spec,cancel=cancel)
        return destination
    # Reuse verified cached archives on this machine without copying their bytes.
    sibling = root.parent/'runtime-gen-v1'/'downloads'/name
    if not name.startswith(('models/','sources/hunyuan/')) and sibling.is_file():
        _check(sibling,spec,cancel=cancel)
        return sibling
    if archive:
        destination.parent.mkdir(parents=True,exist_ok=True)
        common._extract_verified(archive,name,destination,spec['size'],spec['sha256'],cancel)
    elif allow_network:
        shared._download(destination,spec,progress,cancel)
    else: raise ValueError('缺少本地文件：'+name)
    return destination


def prepare_runtime(root, progress=lambda *_:None, cancel=lambda:False, allow_network=False,
                    force_reinstall=False, profile=None, high_depth=False, bundle=None, upscale=False):
    if profile not in (None,'cuda') or high_depth or upscale: raise ValueError('请使用多图模型准备入口')
    if not allow_network and not bundle and not force_reinstall: return verify_runtime(root,full=True)
    shared._check_platform()
    root = Path(root).absolute(); shared._no_links(root)
    values=catalog_for_root(root);data=values[0];marker=_marker(values)
    if root.exists() and any(root.iterdir()) and not (root/'.isb-runtime.json').is_file():
        raise ValueError('目标目录非空且不属于多图环境，请换一个目录')
    root.mkdir(parents=True,exist_ok=True)
    if not (root/'.isb-runtime.json').exists():
        with (root/'.isb-runtime.json').open('x',encoding='utf-8') as stream: json.dump(marker,stream)
    archive=None
    if bundle:
        shared._no_links(bundle)
        archive=zipfile.ZipFile(bundle)
        try:_validate_bundle(archive)
        except Exception:archive.close();raise
    try:
        with common._prepare_lock(root):
            if not force_reinstall:
                try:return verify_runtime(root,full=True)
                except (OSError,ValueError,RuntimeError,KeyError):pass
            missing=sum(s['size'] for name,s in artifacts(data)
                if not (root/name).is_file() and not (root/'downloads'/name).is_file()
                and not (root.parent/'runtime-gen-v1'/'downloads'/name).is_file())
            needed=missing+5*1024**3
            free=shutil.disk_usage(root).free
            if free<needed:raise RuntimeError(f'空间不足，需要 {needed/1024**3:.1f} GiB，剩余 {free/1024**3:.1f} GiB')
            paths={}
            for name,spec in artifacts(data):
                common._cancelled(cancel)
                progress('prepare_file',dict(detail=name))
                paths[name]=_obtain(root,name,spec,archive,allow_network,progress,cancel)
            shared._extract_tree(paths['python/'+data['python_runtime']['filename']],root/'python',cancel=cancel)
            shared._run(root,[root/'python/tools/python.exe','-I','-B','-m','venv','--copies',root/'venv'],progress,cancel,'create_venv',180)
            # The small pure-Python vendor uses the existing verified installer.
            vendor_name='sources/'+data['vendor']['filename']
            vendor_target=root/'downloads'/vendor_name
            if paths[vendor_name]!=vendor_target:
                vendor_target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(paths[vendor_name],vendor_target)
            shared._install_vendor(root,data,cancel)
            requirements=root/'.offline-requirements.txt'
            rows=[f'{d["name"]} @ {paths["wheels/"+d["wheel"]].as_uri()} --hash=sha256:{d["sha256"]}' for d in data['dependencies']]
            requirements.write_text('\n'.join(rows)+'\n',encoding='utf-8')
            try:
                shared._run(root,[python_path(root),'-I','-B','-m','pip','--isolated','install','--disable-pip-version-check',
                    '--no-cache-dir','--no-deps','--require-hashes','--no-index',
                    *(['--force-reinstall'] if force_reinstall else []),'-r',requirements],progress,cancel,'install_dependencies')
            finally:requirements.unlink(missing_ok=True)
            shared._run(root,[python_path(root),'-I','-B','-m','pip','check'],progress,cancel,'pip_check',120)
            state=_probe(root,data,progress,cancel)
            state.update(marker,provider=PROVIDER,verified_at=time.time())
            try:
                from .data_paths import atomic_json
            except ImportError:
                from data_paths import atomic_json
            atomic_json(root/'environment.json',state)
            return verify_runtime(root)
    finally:
        if archive:archive.close()
