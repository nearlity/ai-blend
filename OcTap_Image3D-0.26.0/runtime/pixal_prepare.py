"""Connected Pixal3D generation environment; weights and Python are pinned by catalog.

The environment is an existing local directory (venv + models). Preparation never
downloads; it only verifies the pinned files and imports.
"""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PROVIDER = 'PyTorchCUDA'
_VERIFIED = {}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def catalog():
    return json.loads((HERE/'pixal_generate_catalog.json').read_text(encoding='utf8'))


def catalog_for_root(root=None):
    return catalog(), _sha256(HERE/'pixal_generate_catalog.json'), _sha256(HERE/'pixal_requirements.lock')


def python_path(root):
    return Path(root)/'venv/Scripts/python.exe'


def _identity(path):
    stat = path.stat()
    return (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _check(root, entry, full=False, cancel=lambda: False):
    path = Path(root)/entry['path']
    if path.is_symlink() or not path.is_file() or path.stat().st_size != entry['size']:
        raise ValueError('Pixal3D 文件缺失或大小不符：'+entry['path'])
    if not full:
        return
    key = _identity(path)+(entry['sha256'],)
    if _VERIFIED.get(key):
        return
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(16 << 20):
            if cancel():
                raise InterruptedError('Pixal3D 校验已取消')
            digest.update(chunk)
    if digest.hexdigest() != entry['sha256']:
        raise ValueError('Pixal3D 文件校验失败：'+entry['path'])
    _VERIFIED[key] = True


def _probe(root):
    code = ("import json,sys,torch,o_voxel,cumesh,flex_gemm,nvdiffrast,transformers;"
            "print(json.dumps(dict(python=sys.version,cuda=torch.version.cuda,available=torch.cuda.is_available())))")
    result = subprocess.run([str(python_path(root)), '-I', '-B', '-c', code], capture_output=True, text=True, timeout=240,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise ValueError('Pixal3D 依赖无法导入：'+result.stderr[-600:])
    return json.loads(result.stdout.strip().splitlines()[-1])


def required_files(data, multiview=False):
    return [entry for entry in data['files'] if multiview or
            not (entry['path'].endswith('pipeline_mv.json') or '_mv.' in entry['path'])]


def verify_runtime(root, full=False, depth_model='generate', metadata_only=False, cancel=lambda: False, progress=None, multiview=False):
    if depth_model not in ('generate', 'pixal', 'pixal3d'):
        raise ValueError('未知 Pixal3D 模型')
    root = Path(root).absolute()
    if not python_path(root).is_file():
        raise ValueError('缺少 Pixal3D Python')
    data, catalog_hash, requirements_hash = catalog_for_root(root)
    files = required_files(data, multiview)
    for index, entry in enumerate(files):
        if progress:
            progress('verify_runtime', dict(completed=index, total=len(files), detail='校验 Pixal3D：'+entry['path']))
        _check(root, entry, full=full and not metadata_only, cancel=cancel)
    probe = _probe(root) if full else None
    model = data['model']
    return dict(ready=True, runtime_root=str(root), python=str(python_path(root)), backend='pixal',
                model_id=model['id'], model_revision=model['revision'], model_sha256=model['sha256'],
                source_root=str(root/'source'), source_revision=data['source_revision'], provider=PROVIDER,
                catalog_sha256=catalog_hash, requirements_sha256=requirements_hash, probe=probe)


def metadata_status(root):
    root = Path(root).absolute()
    issues = []
    try:
        if not python_path(root).is_file():
            raise ValueError('缺少 Pixal3D Python')
        for entry in required_files(catalog()):
            _check(root, entry)
    except (OSError, ValueError, KeyError) as exc:
        issues.append(str(exc))
    state = 'installed' if not issues else 'invalid' if root.exists() else 'missing'
    return dict(runtime_root=str(root), python=str(python_path(root)), provider=PROVIDER, backend='pixal',
                scan_kind='metadata_and_file_size',
                depth=dict(state=state, installed=not issues, verified=False, issues=issues,
                           label='已安装' if not issues else '需检查' if state == 'invalid' else '未安装', verified_at=None))


def prepare_runtime(root, progress=lambda *_: None, cancel=lambda: False, allow_network=False, force_reinstall=False,
                    profile=None, high_depth=False, bundle=None, **_ignored):
    """Explicit check only: full SHA256 plus import probe. Nothing is installed."""
    if bundle or force_reinstall:
        raise ValueError('Pixal3D 环境请在设置中连接现有目录，暂不支持离线包安装')
    return verify_runtime(root, full=True, cancel=cancel, progress=progress)
