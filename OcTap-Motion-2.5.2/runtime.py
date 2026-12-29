"""Lightweight runtime discovery; never import torch into Blender."""
from pathlib import Path
import json
import os
import shutil
import sys
import zipfile
import ast
import struct
import hashlib
import platform
from contextlib import contextmanager
from functools import lru_cache

try:
    from .storage import data_root, atomic_json, read_json, file_hash
except ImportError:
    from storage import data_root, atomic_json, read_json, file_hash

UPSTREAM_COMMIT = '08777f328fc6e70939d4f4fa86013fa3bdd6d4ab'
MODEL_URLS = {'smplx': 'https://smpl-x.is.tue.mpg.de/', 'mano': 'https://mano.is.tue.mpg.de/'}
PUBLIC_MODELS = (
    ('gvhmr/gvhmr_siga24_release.ckpt', 163508011, '4fae7da2de388d5da3514cb27a2d003f364dacb280e9cf88972b710e589c6b91'),
    ('yolo/yolov8x.pt', 136867539, 'c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b'),
    ('hmr2/epoch=10-step=25000.ckpt', 2709494041, '2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e'),
    ('rtmpose/rtmpose-m.onnx', 54330655, '5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c'),
    ('mediapipe/hand_landmarker.task', 7819105, 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'),
)


def network_allowed():
    """Only Blender's native online-access switch grants interactive access."""
    try:
        import bpy
    except ImportError:
        return False
    return bool(getattr(bpy.app, 'online_access', False))


def require_network(allowed=None):
    permitted = network_allowed() if allowed is None else allowed is True
    if not permitted:
        raise PermissionError('联网已关闭，请在 Blender 偏好中允许联网。本地功能仍可用。')
    return True


class RuntimeBusyError(RuntimeError):
    pass


@contextmanager
def exclusive_runtime(operation='video', *, root=None):
    """OS-held lock shared by inference and installers; process death releases it."""
    root = Path(root).resolve() if root is not None else runtime_root()
    root.mkdir(parents=True, exist_ok=True)
    handle = (root / '.ai-runtime.lock').open('a+b')
    if handle.tell() == 0:
        handle.write(b'0')
        handle.flush()
    handle.seek(0)
    try:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeBusyError('AI 环境正用于其他计算或安装，请等待当前任务完成。') from exc
        atomic_json(root / 'runtime-owner.json', {'pid': os.getpid(), 'operation': operation})
        try:
            yield
        finally:
            atomic_json(root / 'runtime-owner.json', {'pid': None, 'operation': None})
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


@contextmanager
def wait_runtime(operation, folder):
    """Owned render workers wait cooperatively; a lock file alone is not busy."""
    import time
    folder = Path(folder)
    started = time.monotonic()
    while True:
        if any((folder / name).exists() for name in ('cancel', 'cancel.request', 'cancel.flag')):
            raise InterruptedError('已取消')
        lease = exclusive_runtime(operation)
        try:
            lease.__enter__()
            break
        except RuntimeBusyError:
            if time.monotonic() - started > 1800:
                raise TimeoutError('等待 AI 任务超时，可重试')
            atomic_json(folder / 'progress.json', {'message': '等待 AI 任务完成'})
            time.sleep(.5)
    try:
        yield
    finally:
        lease.__exit__(None, None, None)


def runtime_root():
    try:
        config = json.loads((data_root() / 'runtime-config.json').read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        config = {}
    return Path(config.get('root') or data_root()).expanduser().resolve()


def runtime_python():
    venv = runtime_root() / 'runtime'
    if os.name != 'nt':
        return venv / 'bin/python'
    executable = venv / 'Scripts/python.exe'
    try:
        # A junction can lengthen every native DLL path in site-packages.
        # Resolve the environment directory, keeping its Python launcher intact.
        target = venv.resolve(strict=True) / 'Scripts/python.exe'
        if len(str(target)) < len(str(executable)) and target.samefile(executable):
            return target
    except (OSError, RuntimeError):
        pass
    return executable


@lru_cache(maxsize=1)
def _validation_host():
    """Bind a local check to this installation of the OS without storing its ID."""
    machine_id = ''
    if os.name == 'nt':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r'SOFTWARE\Microsoft\Cryptography', 0,
                    winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
                machine_id = str(winreg.QueryValueEx(key, 'MachineGuid')[0])
        except (ImportError, OSError):
            pass
    identity = '\0'.join(('octap-motion-runtime-v1', platform.system(),
                          platform.machine(), platform.node(), machine_id))
    return hashlib.sha256(identity.encode('utf-8')).hexdigest()


def validation_context(python=None):
    """Portable bundles need a new local check after a move or computer change."""
    identity={'schema': 1, 'host': _validation_host(),
              'python': os.path.normcase(os.path.realpath(python or runtime_python()))}
    if identity['python']==os.path.normcase(os.path.realpath(runtime_python())):
        try:
            from .compute_devices import selected
        except ImportError:
            from compute_devices import selected
        if selected()!='AUTO':identity['gpu_uuid']=selected()
    return identity


def model_index():
    index = read_json(runtime_root() / 'models/model-index.json', {}) or {}
    config = read_json(data_root() / 'runtime-config.json', {}) or {}
    for key, path in config.get('model_paths', {}).items():
        if key in {'smplx', 'mano'} and path:
            existing = index.get(key, {})
            if Path(existing.get('path') or '.').resolve() != Path(path).resolve():
                index[key] = {'path': path, 'user_provided': True}
    return index


def discover_models():
    """Only inspect managed paths; UI drawing must not scan whole disks."""
    root = runtime_root()
    names = {'smplx': 'smplx/SMPLX_NEUTRAL.npz', 'mano': 'mano/MANO_RIGHT.pkl'}
    models = {}
    config = model_index()
    for key, relative in names.items():
        candidates = [root / 'models' / relative]
        if key == 'mano':
            candidates += [root / 'models/mano/MANO_RIGHT.npz']
        configured = config.get(key, {}).get('path')
        if configured:
            candidates.insert(0, Path(configured))
        found = next((p for p in candidates if p.is_file() and p.stat().st_size > 1024), None)
        models[key] = {'path': str(found) if found else '', 'present': bool(found),
                       'required': key == 'smplx', 'url': MODEL_URLS[key]}
    models['weights'] = read_json(root / 'models/weights-manifest.json', {}) or {}
    models['weights']['ready'] = all(
        (root / 'models/checkpoints' / relative).is_file()
        and (root / 'models/checkpoints' / relative).stat().st_size == size
        for relative, size, _ in PUBLIC_MODELS[:4])
    return models


def status():
    try:
        from .hand_runtime import status as hand_status
    except ImportError:
        from hand_runtime import status as hand_status
    root = runtime_root()
    py = runtime_python()
    probe = read_json(root / 'runtime-status.json', {}) or {}
    models = discover_models()
    verified_here = probe.get('validation') == validation_context(py)
    runtime_ready = (py.is_file() and verified_here
                     and probe.get('runtime_ready') is True
                     and probe.get('cuda') is True and probe.get('gpu_executed') is True
                     and probe.get('upstream_commit') == UPSTREAM_COMMIT)
    missing = []
    if not runtime_ready:
        missing.append('独立 AI 环境')
    if not models['smplx']['present']:
        missing.append('SMPLX_NEUTRAL.npz（需本人从官网取得）')
    if not models['weights']['ready']:
        missing.append('公开 AI 模型（请下载）')
    steps = []
    if not runtime_ready or not models['weights']['ready']:
        steps.append({'action': 'SETUP', 'label': '准备环境和模型',
                      'detail': '仅下载缺失的公开组件；已有模型校验后复用'})
    if not models['smplx']['present']:
        steps.append({'action': 'MODEL', 'label': '导入 SMPL-X',
                      'detail': '本人从官网取得 NPZ 或官方 ZIP；不代替接受许可'})
    return {'root': str(root), 'python': str(py), 'runtime_ready': runtime_ready,
            'files_ready': py.is_file() and models['weights']['ready'] and models['smplx']['present'],
            'hands': hand_status(),
            'ready': runtime_ready and not missing, 'models': models,
            'device': probe.get('device', '未检查') if runtime_ready else '未检查',
            'cuda': runtime_ready, 'validated_here': verified_here,
            'missing': missing, 'probe': probe,
            'weights_ready': models['weights'].get('ready', False), 'steps': steps}


def generation_readiness(info, detect_hands=False):
    """Give the generation panel one actionable state, distinct from installation."""
    if not info.get('files_ready'):
        return {'state': 'install', 'label': '缺少视频 AI 或人体模型',
                'action': 'OPEN_RESOURCE_SETUP', 'button': '安装 / 连接资源'}
    hands = info.get('hands', {})
    if detect_hands and not (Path(hands.get('python') or '').is_file() and hands.get('model_ready')):
        return {'state': 'install', 'label': '缺少手指组件',
                'action': 'OPEN_RESOURCE_SETUP', 'button': '安装 / 连接资源'}
    if not info.get('ready') or (detect_hands and not hands.get('ready')):
        return {'state': 'check', 'label': '生成时自动检查环境',
                'action': 'CHECK_RUNTIME', 'button': '检查环境'}
    return {'state': 'ready', 'label': '已就绪', 'action': '', 'button': ''}


def bootstrap_python():
    if runtime_python().is_file():
        return str(runtime_python())
    if Path(sys.executable).name.lower().startswith('python'):
        return sys.executable
    for candidate in (Path(sys.prefix) / 'bin/python.exe', Path(sys.prefix) / 'python.exe'):
        if candidate.is_file():
            return str(candidate)
    found = shutil.which('python') or shutil.which('python3')
    if found and 'windowsapps' not in found.lower():
        return found
    raise RuntimeError('找不到可用 Python。请先安装 Python 3.11 或配置独立环境。')


def _job_path(path):
    path = Path(path)
    return path / 'job.json' if path.suffix.lower() != '.json' else path


def setup_command(job_dir):
    return [bootstrap_python(), '-E', '-s', '-B', str(Path(__file__).with_name('setup_runtime.py')), '--job', str(_job_path(job_dir))]


def video_command(job_dir):
    py = runtime_python()
    if not py.is_file():
        raise RuntimeError('请先准备独立 AI 环境。')
    return [str(py), '-E', '-s', '-B', str(Path(__file__).with_name('video_worker.py')), '--job', str(_job_path(job_dir))]


def import_model(filepath):
    with exclusive_runtime('model-import'):
        return _import_model(filepath)


def _import_model(filepath):
    """Import a user-obtained model; never fetch or accept a gated license."""
    source = Path(filepath).expanduser().resolve()
    name = source.name.upper()
    if not source.is_file():
        raise ValueError('模型文件不存在。')
    if name not in {'SMPLX_NEUTRAL.NPZ', 'MANO_RIGHT.PKL', 'MANO_RIGHT.NPZ'}:
        raise ValueError('请选择 SMPLX_NEUTRAL.npz 或 MANO_RIGHT.pkl/.npz。')
    if source.stat().st_size < 1024:
        raise ValueError('模型文件过小，可能尚未下载完成。')
    if name.endswith('.NPZ'):
        try:
            with zipfile.ZipFile(source) as archive:
                if not any(Path(n).name == 'v_template.npy' for n in archive.namelist()):
                    raise ValueError('NPZ 不包含人体模板 v_template。')
                if archive.testzip() is not None:
                    raise ValueError('模型压缩数据损坏。')
                if name.startswith('SMPLX'):
                    raw = archive.read(next(n for n in archive.namelist() if Path(n).name == 'v_template.npy'))
                    if raw[:6] != b'\x93NUMPY':
                        raise ValueError('人体模板不是有效 NumPy 数据。')
                    size_bytes = 2 if raw[6] == 1 else 4
                    header_length = int.from_bytes(raw[8:8 + size_bytes], 'little')
                    header = ast.literal_eval(raw[8 + size_bytes:8 + size_bytes + header_length].decode('latin1'))
                    if tuple(header.get('shape', ())) != (10475, 3):
                        raise ValueError('需要 SMPL-X 模型（10475 个顶点），不能使用 SMPL 或其他模型。')
        except zipfile.BadZipFile as exc:
            raise ValueError('不是完整的 NPZ 模型文件。') from exc
    kind = 'smplx' if name.startswith('SMPLX') else 'mano'
    canonical = 'SMPLX_NEUTRAL.npz' if kind == 'smplx' else 'MANO_RIGHT' + source.suffix.lower()
    target = runtime_root() / 'models' / kind / canonical
    target.parent.mkdir(parents=True, exist_ok=True)
    checksum = file_hash(source)
    if target.exists() and file_hash(target) != checksum:
        backup = target.with_name(target.name + '.' + file_hash(target)[:12] + '.backup')
        if not backup.exists():
            shutil.copy2(target, backup)
    if source != target:
        temp = target.with_suffix(target.suffix + '.part')
        shutil.copy2(source, temp)
        os.replace(temp, target)
    index_path = runtime_root() / 'models/model-index.json'
    index = read_json(index_path, {}) or {}
    index[kind] = {'path': str(target), 'sha256': checksum, 'source': str(source), 'user_provided': True}
    atomic_json(index_path, index)
    configuration = read_json(data_root() / 'runtime-config.json', {}) or {}
    if kind in configuration.get('model_paths', {}):
        configuration['model_paths'].pop(kind)
        atomic_json(data_root() / 'runtime-config.json', configuration)
    return index[kind]


def import_models_archive(filepath):
    with exclusive_runtime('model-import'):
        return _import_models_archive(filepath)


def _import_models_archive(filepath):
    """Read only the known body/hand models from a user-provided ZIP."""
    import tempfile
    results = []
    allowed = {'SMPLX_NEUTRAL.NPZ', 'MANO_RIGHT.PKL', 'MANO_RIGHT.NPZ'}
    temp_root = runtime_root() / 'tmp'
    temp_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(filepath) as archive, tempfile.TemporaryDirectory(prefix='model-', dir=temp_root) as staging:
        entries = [item for item in archive.infolist() if Path(item.filename).name.upper() in allowed]
        if not entries:
            raise ValueError('压缩包内没有 SMPLX_NEUTRAL.npz 或 MANO_RIGHT 模型。')
        for item in entries:
            if item.file_size > 2 * 1024 ** 3:
                raise ValueError('模型文件超过预期大小，未导入。')
            target = Path(staging) / Path(item.filename).name
            with archive.open(item) as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            results.append(_import_model(target))
    return results


def import_offline(filepath):
    with exclusive_runtime('model-import'):
        return _import_offline(filepath)


def _import_offline(filepath):
    """Import checksum-verified model packs, never arbitrary executable environments.

    Public packs contain manifest.json with format octap-motion-models-v1 and a
    files list of path/sha256. Official user-obtained SMPL-X ZIPs are also accepted.
    """
    import tempfile
    path = Path(filepath).resolve()
    if path.suffix.lower() != '.zip':
        return _import_model(path)
    with zipfile.ZipFile(path) as archive:
        if 'manifest.json' not in archive.namelist():
            return _import_models_archive(path)
        manifest = json.loads(archive.read('manifest.json'))
        if manifest.get('format') != 'octap-motion-models-v1':
            raise ValueError('不是 OcTap 模型资源包；运行环境不能从任意 ZIP 执行。')
        entries = manifest.get('files', [])
        if not entries:
            raise ValueError('资源包清单为空。')
        temp_root = runtime_root() / 'tmp'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='offline-', dir=temp_root) as staging:
            validated = []
            for entry in entries:
                relative = entry.get('path', '')
                parts = Path(relative).parts
                if (Path(relative).is_absolute() or '..' in parts or '\\' in relative
                        or not relative.startswith('models/checkpoints/')
                        or Path(relative).suffix.lower() not in {'.ckpt', '.pt', '.pth', '.onnx', '.npz', '.task'}):
                    raise ValueError('资源包包含不允许的路径或文件类型。')
                allowed = {f'models/checkpoints/{name}': checksum for name, _, checksum in PUBLIC_MODELS}
                if relative not in allowed or entry.get('sha256') != allowed[relative]:
                    raise ValueError('资源包的模型版本与当前算法不匹配。')
                destination = Path(staging) / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(relative) as source, destination.open('wb') as target:
                    shutil.copyfileobj(source, target)
                if file_hash(destination) != entry.get('sha256'):
                    raise ValueError(f'{Path(relative).name} 校验失败，资源包没有导入。')
                validated.append((destination, runtime_root() / relative))
            for source, target in validated:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and file_hash(target) != file_hash(source):
                    backup = target.with_name(target.name + '.' + file_hash(target)[:12] + '.backup')
                    if not backup.exists():
                        shutil.copy2(target, backup)
                os.replace(source, target)
    return {'imported': [str(target) for _, target in validated], 'count': len(validated)}

