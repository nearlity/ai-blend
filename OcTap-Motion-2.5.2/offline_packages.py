"""Content-identified, catalog-pinned Motion offline packages (no Blender dependency)."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import zipfile
from contextlib import contextmanager

FORMAT = 'octap-motion-offline-v1'
PRODUCT = 'octap_motion2imgvid'
FEATURES = {
    'video': ('视频 / 照片 AI', 'gvhmr-1.6.1-py311-cu128'),
    'interaction': ('双人互动', 'closeint-0904267-hmr2b-samurai'),
    'interaction_pose': ('互动姿态精修', 'vitpose-h-coco-50e33f40'),
    'semantics': ('素材理解', 'qwen2.5-vl-7b-nf4-transformers4576'),
    'motionbricks': ('动作补间', 'motionbricks-soma-0.2.0-856419dc72ae'),
    'identity': ('人物续接', 'osnet-msmt17-48df972f'),
    'camera': ('镜头预演', 'da3-base-3d835ec1-py311'),
    'ort_compat': ('旧版 Windows 视频兼容', 'onnxruntime-gpu-1.21.0-cp311-win-amd64'),
    'hands': ('手指识别', 'mediapipe-0.10.21-py311'),
    'text': ('文字生成', 'kimodo-soma30-75ed52d2'),
    'smplx': ('人体模型', 'smplx-neutral-10475'),
    'library': ('动作 / 角色库', 'motion-library-v1'),
}
MAX_FILES = 60000
MAX_MANIFEST = 32 * 1024**2
MAX_BYTES = 64 * 1024**3
MAX_ARCHIVE = 40 * 1024**3
SUPPLEMENTS = {
    'identity': '06_人物续接.zip',
    'interaction': '07_双人互动.zip',
    'interaction_pose': '08_互动姿态精修.zip',
    'camera': '09_镜头预演.zip',
    'ort_compat': '10_旧版Windows视频兼容.zip',
    'semantics': '11_素材理解.zip',
    'motionbricks': '12_动作补间.zip',
}
BASE_BUNDLES = {'video':'02_AI_Offline.zip','hands':'02_AI_Offline.zip','text':'02_AI_Offline.zip',
                'smplx':'03_SMPLX.zip','library':'04_Mixamo_Library.zip'}
NUMBERED = {**BASE_BUNDLES, **SUPPLEMENTS}
SETUP = '05_Setup.zip'
VC_MEMBER = '05_Setup/Prerequisites/VC_redist.x64.exe'
_RESERVED = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
             *(f'LPT{i}' for i in range(1, 10))}


class PackageError(ValueError):
    """A positively identified Motion package is damaged or untrusted."""


class IncompatiblePackage(PackageError):
    pass


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d+\.\d+\.\d+', value):
        raise PackageError('版本号无效')
    return tuple(map(int, value.split('.')))


def relative(value):
    if not isinstance(value, str) or not value or len(value) > 240:
        raise PackageError('包内路径无效')
    path = PurePosixPath(value)
    if path.is_absolute() or '\\' in value or ':' in value or str(path) != value:
        raise PackageError('包内路径无效：' + value)
    for part in path.parts:
        if (part in ('.', '..') or part[-1:] in ('.', ' ')
                or part.split('.')[0].upper() in _RESERVED
                or any(ord(c) < 32 or c in '<>"|?*' for c in part)):
            raise PackageError('包内路径无效：' + value)
    return value


def no_links(path):
    """Reject existing symlinks/junctions before interpreting installation paths."""
    path = Path(os.path.abspath(path))
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise PackageError('请选择实际文件夹，不使用链接或目录联接：' + str(part))
    return path


def catalog():
    path = Path(__file__).with_name('offline_catalog.json')
    if not path.is_file():
        return []
    value = json.loads(path.read_text('utf-8'))
    if value.get('format') != 'octap-motion-offline-catalog-v1':
        raise PackageError('插件离线包目录损坏，请重新安装插件')
    return value.get('packages', [])


class _MemberReader(io.RawIOBase):
    """Seek inside a stored outer bundle without a second multi-GB ZIP copy."""
    def __init__(self, path, info):
        self.file=open(path,'rb');self.length=info.file_size;self.position=0
        try:
            self.file.seek(info.header_offset);header=self.file.read(30)
            if len(header)!=30 or header[:4]!=b'PK\x03\x04':raise PackageError('资源包头损坏')
            flags,method=struct.unpack_from('<HH',header,6)
            if method!=zipfile.ZIP_STORED or flags&1:raise PackageError('请先解压外层资源包，再选择其中的组件包')
            names,extra=struct.unpack_from('<HH',header,26)
            self.offset=info.header_offset+30+names+extra
            if self.offset+self.length>os.fstat(self.file.fileno()).st_size:raise PackageError('资源包不完整')
        except Exception:self.file.close();raise

    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        position=offset if whence==0 else self.position+offset if whence==1 else self.length+offset
        if position<0:raise ValueError('Negative seek')
        self.position=position;return position
    def read(self,size=-1):
        size=max(0,self.length-self.position) if size<0 else max(0,min(size,self.length-self.position))
        self.file.seek(self.offset+self.position);value=self.file.read(size);self.position+=len(value);return value
    def close(self):
        self.file.close();super().close()


@contextmanager
def open_archive(path, member=None):
    path=no_links(path)
    if not member:
        with zipfile.ZipFile(path) as archive:yield archive
        return
    relative(member)
    with zipfile.ZipFile(path) as outer:
        info=outer.getinfo(member)
        if info.file_size>MAX_ARCHIVE or info.compress_type!=zipfile.ZIP_STORED or info.flag_bits&1:
            raise PackageError('请先解压外层资源包，再选择其中的组件包')
    with _MemberReader(path,info) as stream:
        with zipfile.ZipFile(stream) as archive:yield archive


def bundle_members(path):
    with zipfile.ZipFile(path) as archive:
        return [i.filename for i in archive.infolist() if re.fullmatch(
            r'(?:02_AI_Offline|03_SMPLX|04_Mixamo_Library)/OcTap-Motion-(?:video|hands|text|smplx|library)-[0-9.]+\.zip',i.filename)]


def _trusted_header(raw, plugin_version, trusted):
    try:
        header = json.loads(raw)
    except (ValueError, UnicodeError):
        return None
    if not isinstance(header, dict) or header.get('product') != PRODUCT:
        return None
    if header.get('format') != FORMAT:
        raise IncompatiblePackage('离线包格式与当前插件不兼容')
    feature = header.get('feature')
    if feature not in FEATURES or header.get('environment') != FEATURES[feature][1]:
        raise IncompatiblePackage('功能或环境版本与当前插件不兼容')
    if header.get('platform') != 'windows-x64':
        raise IncompatiblePackage('需要 Windows x64 离线包')
    version(header.get('version'))
    if version(header.get('min_plugin', '0.0.0')) > version(plugin_version):
        raise IncompatiblePackage('请先升级插件至 ' + header['min_plugin'])
    digest = hashlib.sha256(raw).hexdigest()
    trusted = catalog() if trusted is None else trusted
    if not any(row.get('feature') == feature and row.get('environment') == header['environment']
               and row.get('version') == header['version'] and row.get('manifest_sha256') == digest
               for row in trusted):
        raise PackageError('清单校验未通过，请使用当前插件配套的离线包')
    return header, digest


def inspect(path, plugin_version, trusted=None, *, member=None):
    """Return None for another product; never accept an environment by ZIP name."""
    path = no_links(path)
    identity = path.stat()
    with open_archive(path,member) as archive:
        try:
            header_info = archive.getinfo('manifest.json')
        except KeyError:
            return None
        if header_info.file_size > MAX_MANIFEST:
            return None  # Ownership cannot be established safely.
        raw = archive.read(header_info)
        approved = _trusted_header(raw, plugin_version, trusted)
        if not approved:
            return None
        header, digest = approved
        feature = header['feature']
        if identity.st_size > MAX_ARCHIVE:
            raise PackageError('ZIP 超过单包大小限制')
        entries = archive.infolist()
        if len(entries) > MAX_FILES + 1:
            raise PackageError('包内文件数量超过限制')
        names = set()
        for item in entries:
            relative(item.filename)
            folded = item.filename.casefold()
            if folded in names:
                raise PackageError('包内存在重名文件')
            names.add(folded)
            mode = item.external_attr >> 16
            if item.is_dir() or stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG)):
                raise PackageError('包内不能包含链接或特殊文件')
            if item.flag_bits & 1:
                raise PackageError('离线包不能加密')
        files = header.get('files')
        if not isinstance(files, list) or not files or len(files) > MAX_FILES:
            raise PackageError('文件清单无效')
        expected = {}
        total = 0
        for item in files:
            if not isinstance(item, dict):
                raise PackageError('文件清单无效')
            name = relative(item.get('path'))
            size, checksum = item.get('bytes'), item.get('sha256')
            if name.casefold() in expected or name.casefold() == 'manifest.json':
                raise PackageError('文件清单重名')
            if type(size) is not int or not 0 <= size <= MAX_BYTES or not re.fullmatch('[a-f0-9]{64}', str(checksum)):
                raise PackageError('文件大小或摘要无效：' + name)
            try:
                info = archive.getinfo(name)
            except KeyError as exc:
                raise PackageError('包内缺少文件：' + name) from exc
            if info.file_size != size:
                raise PackageError('文件大小不匹配：' + name)
            expected[name.casefold()] = item
            total += size
        if total > MAX_BYTES:
            raise PackageError('包解压大小超过限制')
        if set(expected) | {'manifest.json'} != names:
            raise PackageError('包内包含未登记文件')
        return {'feature': feature, 'environment': header['environment'], 'version': header['version'],
                'path': str(path), 'member': member, 'archive_bytes': identity.st_size, 'mtime_ns': identity.st_mtime_ns,
                'manifest_sha256': digest, 'bytes': total, 'files': files}


def _source_files(folder):
    if folder.is_file():
        return [folder], [], []
    directories = [folder]
    with os.scandir(folder) as entries:
        for entry in entries:
            if (entry.name.startswith('.') or entry.name.casefold() in {'components', 'install-temp'}
                    or not entry.is_dir(follow_symlinks=False)):
                continue
            if os.name == 'nt' and entry.stat(follow_symlinks=False).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                continue
            directories.append(Path(entry.path))
    archives, manifests, installers = [], [], []
    for base in directories:
        archives.extend(base.glob('*.zip'))
        manifest = base/'manifest.json'
        if manifest.is_file():
            manifests.append(manifest)
        if ((base/VC_MEMBER).is_file() or
                base.name.casefold()=='05_setup' and (base/'Prerequisites/VC_redist.x64.exe').is_file()):
            installers.append(base)
    if len(archives) > 256:
        raise PackageError('ZIP 过多，请直接选择 AI 离线包文件夹')
    return archives, manifests, installers


def _extracted_header(manifest):
    path = no_links(manifest)
    if path.stat().st_size > MAX_MANIFEST:
        return None
    raw = path.read_bytes()
    try:
        header = json.loads(raw)
    except (ValueError, UnicodeError):
        return None
    if isinstance(header, dict) and header.get('product') == PRODUCT and header.get('feature') in SUPPLEMENTS:
        return header, raw
    return None


def has_install_source(folder):
    """Cheap picker probe. The worker validates package ownership, signatures and payloads."""
    archives, manifests, installers = _source_files(folder)
    known = {name.casefold() for name in (*NUMBERED.values(), SETUP)}
    component_prefixes = tuple('octap-motion-'+key+'-' for key in FEATURES)
    if installers or any(path.name.casefold() in known or path.name.casefold().startswith(component_prefixes)
                         for path in archives):
        return True
    if any(_extracted_header(path) for path in manifests):
        return True
    for path in archives:
        try:
            with zipfile.ZipFile(no_links(path)) as archive:
                if 'manifest.json' in archive.namelist():
                    info = archive.getinfo('manifest.json')
                    if info.file_size <= MAX_MANIFEST:
                        raw = json.loads(archive.read(info))
                        if isinstance(raw, dict) and raw.get('product') == PRODUCT:
                            return True
                elif bundle_members(path):
                    return True
        except (OSError, ValueError, zipfile.BadZipFile, RuntimeError):
            continue
    return False


def scan(folder, plugin_version, trusted=None, *, features=None):
    folder = no_links(folder)
    if folder == Path(folder.anchor) or not (folder.is_dir() or folder.is_file() and folder.suffix.lower()=='.zip'):
        raise PackageError('请选择离线包所在文件夹，不要选择整个磁盘')
    paths, manifests, installers = _source_files(folder)
    candidates, errors, ignored, unsupported = {}, [], [], []
    setup = str(installers[0]) if installers else ''
    for path in sorted(set(paths)):
        expected = {f for f, name in NUMBERED.items() if name.casefold()==path.name.casefold()}
        if features and expected and expected.isdisjoint(features):
            continue
        is_setup = path.name.casefold()==SETUP.casefold()
        if is_setup and features and not {'video','text','hands'}.intersection(features):
            continue
        try:
            if is_setup:
                with zipfile.ZipFile(no_links(path)) as archive:
                    members=[i for i in archive.infolist() if i.filename==VC_MEMBER]
                    if len(members)!=1 or not 0 < members[0].file_size <= 64*1024**2 or members[0].flag_bits & 1:
                        raise PackageError('05 包缺少可读取的微软 C++ x64 安装程序，请重新下载')
                setup=str(path)
                continue
            values=[inspect(path, plugin_version, trusted)]
            if values==[None]:values=[inspect(path,plugin_version,trusted,member=m) for m in bundle_members(path)]
            values=[v for v in values if v is not None]
            if expected:
                actual={v['feature'] for v in values}
                missing=expected-actual
                if missing or actual-expected:
                    names='、'.join(FEATURES[f][0] for f in sorted(missing or expected))
                    errors.append({'file':path.name,'reason':'资源包内容不符，请重新下载完整包（'+names+'）'})
            if not values:
                ignored.append(path.name)
            else:
                for value in values:candidates.setdefault(value['feature'], []).append(value)
        except IncompatiblePackage as exc:
            unsupported.append({'file': path.name, 'reason': str(exc)})
        except PackageError as exc:
            errors.append({'file': path.name, 'reason': str(exc)})
        except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
            if expected or is_setup or folder.is_file():
                if isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33):
                    reason='无法读取 ZIP，请关闭占用程序，确认读取权限后继续安装'
                else:
                    reason='无法读取 ZIP，请重新下载或重新选择文件'
                errors.append({'file':path.name,'reason':reason})
            else:
                ignored.append(path.name + '（无法读取）')
    selected = {}
    for feature, values in candidates.items():
        best = max(version(row['version']) for row in values)
        newest = [row for row in values if version(row['version']) == best]
        if len({row['manifest_sha256'] for row in newest}) > 1:
            errors.append({'file': FEATURES[feature][0], 'reason': '同版本存在不同内容，请选择唯一的配套包'})
        else:
            selected[feature] = sorted(newest, key=lambda row: row['path'])[0]
    expanded = {}
    for manifest in sorted(manifests):
        try:
            candidate = _extracted_header(manifest)
            if candidate is None:
                continue
            header, raw = candidate
            feature = header['feature']
            if features and feature not in features:
                continue
            header, digest = _trusted_header(raw, plugin_version, trusted)
            item = dict(feature=feature, path=str(manifest.parent), manifest_path=str(manifest),
                        manifest_sha256=digest, files=header['files'])
            if feature in selected and selected[feature]['manifest_sha256'] != digest:
                continue
            if feature in expanded and expanded[feature]['manifest_sha256'] != digest:
                raise PackageError('有多份已解压资源，请选择对应子文件夹')
            expanded[feature] = item
        except IncompatiblePackage as exc:
            unsupported.append(dict(file=str(manifest.parent), reason=str(exc)))
        except (OSError, ValueError) as exc:
            errors.append(dict(file=str(manifest.parent), reason=str(exc)))
    return {'packages':selected,'expanded':expanded,'errors':errors,'unsupported':unsupported,'ignored':ignored,'setup':setup}


def free_bytes(target):
    path = no_links(target)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def allocation_unit(target):
    if os.name=='nt' and target:
        import ctypes
        sectors=ctypes.c_ulong();size=ctypes.c_ulong();free=ctypes.c_ulong();total=ctypes.c_ulong()
        if ctypes.windll.kernel32.GetDiskFreeSpaceW(str(Path(target).absolute().anchor),
                ctypes.byref(sectors),ctypes.byref(size),ctypes.byref(free),ctypes.byref(total)):
            return sectors.value*size.value
    return 4096


def required_bytes(packages, target=None):
    # exFAT can allocate 1 MB even to a tiny .py file. Include directory clusters.
    cluster=allocation_unit(target);total=0
    for package in packages:
        parents=set()
        for row in package['files']:
            total+=((row['bytes']+cluster-1)//cluster)*cluster
            parents.update(str(p) for p in PurePosixPath(row['path']).parents)
        total+=len(parents)*cluster
    return total+1024**3


def extract_steps(package, destination, *, cancelled=lambda: False):
    """Yield byte progress while extracting; never execute files or overwrite a destination."""
    destination = no_links(destination)
    if destination.exists():
        raise PackageError('安装暂存目录已存在，请使用新的安装会话')
    source = no_links(package['path']); identity = source.stat()
    if identity.st_size != package['archive_bytes'] or identity.st_mtime_ns != package['mtime_ns']:
        raise PackageError('离线包已改变，请重新选择文件夹')
    with open_archive(source,package.get('member')) as archive:
        if hashlib.sha256(archive.read('manifest.json')).hexdigest() != package['manifest_sha256']:
            raise PackageError('离线包清单已改变')
        destination.mkdir(parents=True)
        completed = 0
        for row in package['files']:
            relative(row['path'])
            target = no_links(destination / row['path'])
            if not target.is_relative_to(destination):
                raise PackageError('包内路径越界')
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(); size = 0
            with archive.open(row['path']) as incoming, target.open('xb') as outgoing:
                while True:
                    if cancelled():
                        raise InterruptedError('已取消安装')
                    block = incoming.read(4 * 1024**2)
                    if not block:
                        break
                    size += len(block)
                    if size > row['bytes']:
                        raise PackageError('解压大小超过清单：' + row['path'])
                    digest.update(block); outgoing.write(block); completed += len(block)
                    yield {'completed': completed, 'total': package['bytes'], 'file': row['path']}
            if size != row['bytes'] or digest.hexdigest() != row['sha256']:
                raise PackageError('文件校验失败：' + row['path'])
        if cancelled():
            raise InterruptedError('已取消安装')
