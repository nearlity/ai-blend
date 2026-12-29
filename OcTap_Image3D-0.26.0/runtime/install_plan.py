"""Offline feature discovery and bounded preflight, independent of Blender UI."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tomllib
import threading
import zipfile

try:
    from . import prepare, gen_prepare, moge3_prepare, hunyuan_prepare, paint_prepare, data_paths
    from .mesh_asset import no_links
except ImportError:
    import prepare,gen_prepare,moge3_prepare,hunyuan_prepare,paint_prepare,data_paths
    from mesh_asset import no_links

FEATURES={
    'base':dict(label='基础 AI · Fast / Basic / 去背景 / 高清',folder='runtime-base-v1',field='runtime_root',backend='onnx'),
    'pro':dict(label='高质量深度 · Pro',folder='runtime-pro-v1',field='pro_runtime_root',backend='moge3'),
    'generate':dict(label='Generate3D · 生成 / 模型细化 / 贴图',folder='generate-0.25.0',field='engine_dir',backend='native'),
    'triposr':dict(label='完整生成 · 快速',folder='runtime-gen-v1',field='gen_runtime_root',backend='triposr'),
    'hunyuan':dict(label='完整生成 · 单图 / 多图',folder='runtime-hunyuan-v1',field='hunyuan_runtime_root',backend='hunyuan'),
    'paint':dict(label='Paint · 贴图',folder='runtime-paint-v1',field='paint_runtime_root',backend='paint')}
FORMATS={prepare.BUNDLE_FORMAT:'base',moge3_prepare.BUNDLE_FORMAT:'pro',gen_prepare.BUNDLE_FORMAT:'triposr',hunyuan_prepare.BUNDLE_FORMAT:'hunyuan'}


class NotAIBundle(ValueError):
    """A recognized Blender extension is not a damaged AI model bundle."""


def _is_blender_extension(archive, entries):
    names={entry.filename for entry in entries}
    if 'manifest.json' in names:return False
    for entry in entries:
        parts=entry.filename.split('/')
        if len(parts)>2 or parts[-1]!='blender_manifest.toml' or entry.file_size>16384:continue
        prefix=entry.filename[:-len('blender_manifest.toml')]
        if prefix+'__init__.py' not in names:continue
        try:metadata=tomllib.loads(archive.read(entry).decode('utf-8'))
        except (ValueError,UnicodeDecodeError):continue
        if metadata.get('schema_version')=='1.0.0' and metadata.get('type')=='add-on' and isinstance(metadata.get('id'),str):
            return True
    return False


def inspect_bundle(path):
    path=no_links(Path(path).absolute())
    # New 07-12 archives have their own bounded validator and installer. Identify
    # them before applying the smaller 02-06 member/size limits in a mixed folder.
    if path.is_file() and 0<path.stat().st_size<=128*1024**3:
        with zipfile.ZipFile(path) as archive:
            if 'resource-manifest.json' in archive.namelist():
                try:
                    from . import generate_bundle
                except ImportError:
                    import generate_bundle
                return generate_bundle.inspect_bundle(path)
            if 'optional-bundle.json' in archive.namelist():
                raise NotAIBundle('07-12 新增引擎包，请使用安装新增引擎入口')
    if not path.is_file() or path.stat().st_size>16*1024**3:raise ValueError('离线包不存在或超过大小限制')
    with zipfile.ZipFile(path) as archive:
        entries=archive.infolist()
        if len(entries)>4096:raise ValueError('包内文件过多')
        if len({e.filename.casefold() for e in entries})!=len(entries):raise ValueError('包内文件重名')
        for entry in entries:
            gen_prepare._relative(entry.filename)
            if stat.S_ISLNK(entry.external_attr>>16):raise ValueError('包内不能包含链接')
        if _is_blender_extension(archive,entries):raise NotAIBundle('Blender 插件包，不是 AI 模型包')
        if any(e.filename==paint_prepare.PREFIX+'文件校验.json' for e in entries):
            artifacts=paint_prepare.validate_bundle(archive);identity=path.stat()
            return dict(feature='paint',path=str(path),size=identity.st_size,mtime_ns=identity.st_mtime_ns,
                required_bytes=sum(a['size'] for a in artifacts.values())+256*1024**2,artifacts=artifacts,
                manifest_sha256=hashlib.sha256(archive.read(paint_prepare.PREFIX+'文件校验.json')).hexdigest())
        # Identify product ownership before applying our package validator.
        # Unrelated archives are not broken Image2Scene installations.
        manifests=[e for e in entries if e.filename=='manifest.json']
        if not manifests:raise NotAIBundle('其他产品或普通 ZIP，已忽略')
        if manifests[0].file_size>1024*1024:raise ValueError('AI 清单过大')
        header=gen_prepare._zip_manifest(archive)
        feature=FORMATS.get(header.get('format'))
        if feature is None:
            if not str(header.get('format','')).startswith(('isb-','image-scene-builder')):
                raise NotAIBundle('其他产品 ZIP，已忽略')
            raise ValueError('本产品 AI 功能包版本不支持')
        if feature=='base':
            values=prepare._catalog(11,'directml')
            prepare._validate_bundle_manifest(archive,header,*values)
            if not {'depth_high','upscale'} <= set(header['models']):
                raise ValueError('基础包缺少 Basic 或高清模型，请选择完整基础包')
            artifacts={'wheels/'+item['file']:dict(size=item['size'],sha256=item['sha256']) for item in header['wheels']}
            for item in list(header['models'].values())+[header.get('python_runtime')]:
                if item:artifacts[item['file']]=dict(size=item['size'],sha256=item['sha256'])
        else:
            module={'pro':moge3_prepare,'triposr':gen_prepare,'hunyuan':hunyuan_prepare}[feature]
            if feature=='hunyuan':module._validate_bundle(archive)
            else:module._validate_bundle(archive,module.catalog())
            artifacts=header['artifacts']
        size=sum(item['size'] for item in artifacts.values())
        required=size+5*1024**3 if feature=='hunyuan' else size*3
        identity=path.stat()
        return dict(feature=feature,path=str(path),size=identity.st_size,mtime_ns=identity.st_mtime_ns,
            required_bytes=required,artifacts=artifacts,manifest_sha256=hashlib.sha256(archive.read('manifest.json')).hexdigest())


def scan(folder):
    folder=no_links(Path(folder).absolute())
    if not folder.is_dir():raise ValueError('请选择离线包所在文件夹')
    paths=[];queue=[(folder,0)];visited=0
    if folder==folder.parent:raise ValueError('请选择离线资源总文件夹，不要选择整个磁盘')
    # The public release root and numbered subfolders need no manual selection.
    while queue:
        current,depth=queue.pop(0);visited+=1
        if visited>64:raise ValueError('目录过多，请选择离线资源总文件夹')
        with os.scandir(current) as entries:
            for index,entry in enumerate(entries):
                if index>=512:raise ValueError('目录文件过多，请选择离线资源总文件夹')
                if entry.is_file(follow_symlinks=False) and entry.name.lower().endswith('.zip'):
                    paths.append(no_links(Path(entry.path)))
                elif depth<2 and entry.is_dir(follow_symlinks=False) and not entry.name.startswith('.') and entry.name.lower() not in {'venv','models','source','downloads','backups','env','env_hy','env_hi3d','env_klein','python','hf-cache','engine','engine_hy','engine_hi3d','engine_hi3d_src'}:
                    queue.append((no_links(Path(entry.path)),depth+1))
                if len(paths)>256:raise ValueError('ZIP 太多，请选择离线资源总文件夹')
    found={};errors=[];ignored=[]
    try:
        from . import resource_components
    except ImportError:
        import resource_components
    try:
        components=resource_components.discover(paths)
        if components and components['manifest_sha256'] not in resource_components.RELEASE_INDEXES:
            raise ValueError('此功能资源索引未通过发行校验，请选择与插件配套的官方离线包')
    except (OSError,ValueError,RuntimeError,KeyError,zipfile.BadZipFile) as exc:
        return dict(bundles={},errors=[dict(file='功能分包',reason=str(exc))],ignored=[])
    if components:
        found['generate']=[components]
        component_paths={components['path'],*(p['path'] for p in components['parts'].values())}
    else:component_paths=set()
    for path in sorted(paths):
        if str(resource_components._file_path(path)) in component_paths:continue
        try:
            value=inspect_bundle(path)
            if components and value['feature'] not in {'base','pro'}:
                ignored.append(dict(file=path.name,reason='已有模型由功能安装器按内容复用'));continue
            found.setdefault(value['feature'],[]).append(value)
        except NotAIBundle as exc:
            ignored.append(dict(file=path.name,reason=str(exc)))
        except (OSError,ValueError,RuntimeError,KeyError,zipfile.BadZipFile) as exc:
            errors.append(dict(file=path.name,reason=str(exc)))
    chosen={}
    for key,values in found.items():
        # Each backend validator admits only its pinned catalog/compatible set.
        # Equivalent payloads are interchangeable; conflicting payloads are not.
        identities={json.dumps(v['artifacts'] if 'artifacts' in v else v['manifest_sha256'],sort_keys=True) for v in values}
        if len(identities)>1:
            errors.append(dict(file=' / '.join(Path(v['path']).name for v in values),
                reason='同功能兼容包内容冲突，请只保留要安装的一份'))
        else: chosen[key]=values[0]
    return dict(bundles=chosen,errors=errors,ignored=ignored)


def verify_steps(bundle):
    path=no_links(bundle['path']);current=path.stat()
    if current.st_size!=bundle['size'] or current.st_mtime_ns!=bundle['mtime_ns']:
        raise ValueError('离线包已改变，请重新选择：'+path.name)
    if bundle.get('feature')=='generate':
        # CRC and every payload SHA are checked while extracting in the worker;
        # do not decompress the 100 GB pack a second time on Blender's UI thread.
        yield dict(detail='Generate3D 资源将在解压时逐项校验',completed=0,total=0)
        return
    total=sum(spec['size'] for spec in bundle['artifacts'].values());completed=0
    with zipfile.ZipFile(path) as archive:
        try:
            for name,spec in bundle['artifacts'].items():
                digest=hashlib.sha256();received=0
                with archive.open(name) as stream:
                    while True:
                        data=stream.read(4*1024**2)
                        if not data:break
                        digest.update(data);received+=len(data);completed+=len(data)
                        yield dict(detail='检查文件',file=path.name,completed=completed,total=total)
                if received!=spec['size'] or digest.hexdigest()!=spec['sha256']:
                    raise ValueError('文件校验失败：'+name)
        except (ValueError,RuntimeError,OSError,zipfile.BadZipFile) as exc:
            raise ValueError('离线包损坏，请重新选择：'+path.name+'；'+str(exc)) from exc
    if path.stat().st_mtime_ns!=bundle['mtime_ns']:raise ValueError('检查期间离线包改变')


class Preflight:
    """Check the supplied archives off the UI thread; publish only progress snapshots."""
    def __init__(self, bundles):
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._progress = {}
        self._error = None
        self._thread = threading.Thread(target=self._run, args=(tuple(bundles),), daemon=True)
        self._thread.start()

    def _run(self, bundles):
        try:
            for bundle in bundles:
                if self._cancel.is_set():return
                for update in verify_steps(bundle):
                    if self._cancel.is_set():return
                    with self._lock:self._progress = update
        except Exception as exc:
            self._error = exc

    def poll(self):
        done = not self._thread.is_alive()
        if done and self._error is not None:
            raise ValueError(str(self._error)) from self._error
        with self._lock:return done, self._progress.copy()

    def close(self):
        self._cancel.set()


def disk_space(path):
    current=no_links(Path(path).absolute())
    while not current.exists() and current!=current.parent:current=current.parent
    return shutil.disk_usage(current).free


def recommend_root(required=8*1024**3):
    candidates=[]
    if os.name=='nt':
        for letter in 'DEFGHIJKLMNOPQRSTUVWXYZC':
            drive=letter+':/'
            if ctypes.windll.kernel32.GetDriveTypeW(drive)!=3:continue
            try:free=shutil.disk_usage(drive).free
            except OSError:continue
            if free>=required:candidates.append((letter!='C',free,Path(drive)/'ImageSceneBuilder'))
    return str(max(candidates)[2] if candidates else data_paths.legacy_root())


def hardware():
    result=dict(cuda=False,compute=None,driver=None,reason='未检测到兼容 NVIDIA 显卡')
    if os.name!='nt':return result
    try:
        cuda=ctypes.WinDLL('nvcuda.dll');count=ctypes.c_int();driver=ctypes.c_int()
        if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value<1:return result
        major,minor=ctypes.c_int(),ctypes.c_int()
        if cuda.cuDeviceComputeCapability(ctypes.byref(major),ctypes.byref(minor),0):return result
        cuda.cuDriverGetVersion(ctypes.byref(driver))
        result.update(cuda=True,compute=[major.value,minor.value],driver=driver.value,reason='')
    except (OSError,AttributeError):pass
    return result


def compatibility(feature, gpu):
    if feature=='base':return ''
    if not gpu.get('cuda'):return gpu.get('reason') or '需要兼容 NVIDIA 显卡'
    minimum=(8,0) if feature in {'pro','triposr','generate'} else (7,5)
    if tuple(gpu.get('compute') or (0,0))<minimum:
        return '当前运行包不支持此显卡架构'
    if (gpu.get('driver') or 0)<(13000 if feature=='generate' else 12000):return '请先更新 NVIDIA 显卡驱动'
    return ''


def session_path():
    override=os.environ.get('ISB_DATA_DIR')
    root=Path(override) if override else data_paths.legacy_root()
    return no_links(root/'installation-session.json')


def automatic_features(existing, bundles, gpu):
    """Only prepare missing, supplied, compatible features."""
    return [key for key in FEATURES if not existing.get(key,{}).get('installed')
            and key in bundles and not compatibility(key,gpu)]


def selected_features(existing,bundles,gpu):
    """Choose supplied compatible resources and resolve Paint's Python dependency."""
    keys=[];skipped=[]
    for key in FEATURES:
        if key not in bundles:continue
        reason=compatibility(key,gpu)
        if reason:skipped.append(dict(feature=key,reason=reason))
        else:keys.append(key)
    if 'paint' in keys:
        if 'hunyuan' not in keys and not existing.get('hunyuan',{}).get('installed'):
            keys.remove('paint');skipped.append(dict(feature='paint',reason='06 Paint 需要 05 Hunyuan 包或已安装的 Hunyuan 环境'))
        elif 'hunyuan' not in keys:keys.append('hunyuan')
    return [key for key in FEATURES if key in keys],skipped


def load_session():
    path=session_path()
    if not path.is_file():return {}
    value=prepare._read_json(path,limit=1024*1024)
    if value.get('schema')!=1:raise ValueError('安装记录格式无效')
    if value.get('status') in {'CHECKING','INSTALLING','COMPONENT','FETCH_COMPONENT'}:
        value.update(status='INTERRUPTED',detail='上次安装未完成，请继续安装')
    return value


def save_session(value):
    data_paths.atomic_json(session_path(),value)
