"""Locate and validate the independent two-person inference component."""
import os,sys
from pathlib import Path
import tempfile
try:
    from .storage import read_json,file_hash,data_root
    from .runtime import runtime_root
except ImportError:
    from storage import read_json,file_hash,data_root
    from runtime import runtime_root

BACKEND='closeint-0904267'
POSE_SHA256='50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc'
MANIFEST_SHA256='76e87667fe4dea0ba3007af96ef78aac38866cef92e21adfb1582e1be881578d'
REQUIRED=('source/demo_module/CloseInt/model/interhuman_diffusion.py',
          'source/data/smpl/J_regressor_halpe.npy','models/closeint.pt',
          'models/hmr2b.ckpt','models/sam2.pt','sam2/sam2/build_sam.py')


def validate_manifest(root):
    if file_hash(Path(root)/'component.json')!=MANIFEST_SHA256:
        raise ValueError('双人互动资源清单不匹配，请重新安装')
    return read_json(Path(root)/'component.json',{})


def locate():
    config=read_json(data_root()/'runtime-config.json',{}) or {}
    explicit=config.get('interaction_root')
    candidates=[Path(explicit)] if explicit else sorted((runtime_root().parents[1]/'interaction').glob('*'),reverse=True)
    for root in candidates:
        try:manifest=validate_manifest(root)
        except (OSError,ValueError):continue
        if manifest.get('backend')==BACKEND and all((root/p).is_file() for p in REQUIRED):
            return root.resolve()
    raise FileNotFoundError('请先安装双人互动资源')


def available():
    try:locate();return True
    except (OSError,ValueError,IndexError):return False


def pose_model(root=None):
    config=read_json(data_root()/'runtime-config.json',{}) or {}
    explicit=config.get('interaction_pose_root')
    candidates=[Path(explicit)] if explicit else sorted(((root or runtime_root()).parents[1]/'interaction_pose').glob('*'),reverse=True)
    for folder in candidates:
        path=folder/'vitpose-h-multi-coco.pth'
        if path.is_file() and path.stat().st_size==2549075546:return path
    return None


def activate(folder,check=lambda:None):
    root=locate();manifest=validate_manifest(root)
    for relative,item in manifest['files'].items():
        check();path=(root/relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size!=item['bytes'] or file_hash(path)!=item['sha256']:
            raise ValueError('双人互动资源损坏，请重新安装')
    for name in ('deps','deps-warp','sam2','source'):
        sys.path.insert(0,str(root/name))
    os.environ['OCTAP_INTERACTION_COMPONENT']=str(root)
    os.environ['OCTAP_INTERACTION_JOB']=str(Path(folder).resolve())
    return root


def paths():
    return Path(os.environ['OCTAP_INTERACTION_JOB']),Path(os.environ['OCTAP_INTERACTION_COMPONENT']),runtime_root()


def warp_cache(folder):
    """Keep the compiled kernels readable by Warp's Windows native file API."""
    job = Path(folder).absolute()
    cache = job / 'warp-cache'
    if os.name != 'nt':
        return cache, None
    try:
        from .previs_path_check import _spellings
    except ImportError:
        from previs_path_check import _spellings

    # Warp appends a module directory and a device-specific filename to the cache path.
    def compatible(path):
        spelling = str(path)
        return path.is_absolute() and spelling.isascii() and len(spelling) <= 160

    for spelling in _spellings(job, job):
        candidate = Path(spelling) / 'warp-cache'
        if compatible(candidate):
            return candidate, None

    roots = [Path(tempfile.gettempdir())]
    if local := os.environ.get('LOCALAPPDATA'):
        roots.append(Path(local) / 'Temp')
    if windows := os.environ.get('SYSTEMROOT'):
        roots.append(Path(windows) / 'Temp')
    for root in dict.fromkeys(roots):
        for spelling in _spellings(root, root):
            parent = Path(spelling)
            if not compatible(parent / 'octap-warp-00000000'):
                continue
            try:
                stage = tempfile.TemporaryDirectory(prefix='octap-warp-', dir=parent, ignore_cleanup_errors=True)
            except OSError:
                continue
            return Path(stage.name), stage
    raise OSError('双人互动所需的 CUDA 缓存找不到可写且足够短的 ASCII 路径。')
