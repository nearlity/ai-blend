"""Private, offline ONNX Runtime fallback for Windows hosts missing DXCore."""
import ctypes
import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

try:
    from .storage import atomic_json, data_root, file_hash, read_json
except ImportError:
    from storage import atomic_json, data_root, file_hash, read_json


WHEEL='onnxruntime_gpu-1.21.0-cp311-cp311-win_amd64.whl'
SHA256='fc9b3a06f219f3ef089ca59acd455c6e78cffff082f23eb1588e78ca8ee22a62'
_active=None
_checked=False


class CompatibilityError(RuntimeError):
    """The base package is intact; fix the supplement or the host, not the video Python."""


_DEFAULT_PROBE="import torch,onnxruntime as ort; assert ort.__version__=='1.22.0', ort.__version__"
_CUDA_PROBE="""import base64,sys
from pathlib import Path
import torch,numpy as np
sys.path.insert(0,sys.argv[1])
import onnxruntime as ort
assert ort.__version__=='1.21.0' and Path(ort.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()),ort.__file__
ort.preload_dlls(directory=str(Path(torch.__file__).resolve().parent/'lib'))
options=ort.SessionOptions()
options.add_session_config_entry('session.disable_cpu_ep_fallback','1')
# An embedded ONNX model multiplies its two-by-two input matrix by itself.
model=base64.b64decode('CAg6SAoRCgF4CgF4EgF5IgZNYXRNdWwSCW9ydF9wcm9iZVoTCgF4Eg4KDAgBEggKAggCCgIIAmITCgF5Eg4KDAgBEggKAggCCgIIAkICEA0=')
session=ort.InferenceSession(model,options,providers=['CUDAExecutionProvider'])
assert session.get_providers()[0]=='CUDAExecutionProvider',session.get_providers()
output=session.run(None,{'x':np.array([[1,2],[3,4]],np.float32)})[0]
assert np.array_equal(output,[[7,10],[15,22]]),output
"""


def locate():
    value=(read_json(data_root()/'runtime-config.json',{}) or {}).get('ort_compat_root')
    if value:
        root=Path(value)
        if (root/WHEEL).is_file():return root
    return None


def validate(root):
    wheel=Path(root)/WHEEL
    if not wheel.is_file() or file_hash(wheel)!=SHA256:
        raise ValueError('旧版 Windows 兼容包校验失败，请重新安装 10 号离线包。')
    return wheel


def _missing_dxcore():
    if (os.name!='nt' or sys.version_info[:2]!=(3,11) or sys.maxsize<=2**32
            or sys.getwindowsversion().major!=10):
        return False
    directory=ctypes.create_unicode_buffer(32768)
    count=ctypes.windll.kernel32.GetSystemDirectoryW(directory,len(directory))
    return 0<count<len(directory) and not (Path(directory.value)/'dxcore.dll').is_file()


def _probe(code, *args):
    try:
        result=subprocess.run([sys.executable,'-I','-B','-X','utf8','-c',code,*map(str,args)],
            capture_output=True,timeout=75,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    except subprocess.TimeoutExpired:
        return False,'姿态组件检查超时'
    diagnostic=(result.stderr+result.stdout).decode('utf8','replace').strip()
    return result.returncode==0,diagnostic[-4000:]


def _stamp(path):
    stat=path.stat()
    return [stat.st_size,stat.st_mtime_ns]


def _inventory(site):
    return {p.relative_to(site).as_posix():_stamp(p) for p in site.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}


def _cached_site(area, record, wheel):
    name=record.get('site','')
    if not name.startswith('site-') or Path(name).name!=name:return None
    path=area/name
    if (record.get('wheel')==_stamp(wheel) and path.is_dir() and not path.is_symlink()
            and record.get('files') and record['files']==_inventory(path)):
        return path
    return None


def _verified_site(root, host, force, base):
    # Keep large files beside the installed supplement. Never write into the
    # video Python, the verified package payload, or another user's active copy.
    area=root.parent/('.ort-cache-'+SHA256[:12])
    area.mkdir(parents=True,exist_ok=True)
    marker=area/('verified-'+host+'.json')
    wheel=root/WHEEL
    record=read_json(marker,{}) or {}
    path=_cached_site(area,record,wheel)
    if path and record.get('base')==base and not force:return path
    validate(root)
    created=path is None
    if created:
        path=Path(tempfile.mkdtemp(prefix='site-',dir=area))
    try:
        if created:
            # The exact, pinned wheel contains only the package and its metadata.
            with zipfile.ZipFile(wheel) as archive:archive.extractall(path)
        ok,error=_probe(_CUDA_PROBE,path)
        if not ok:
            raise RuntimeError('旧版 Windows 兼容组件未通过独立 CUDA 计算检查。'+error[-700:])
        record=dict(site=path.name,wheel=_stamp(wheel),files=_inventory(path),base=base)
        atomic_json(marker,record)
        return path
    except BaseException:
        if created:shutil.rmtree(path,ignore_errors=True)
        raise


def _load(path):
    import torch
    import onnxruntime as ort
    from onnxruntime.capi import onnxruntime_pybind11_state
    if ort.__version__!='1.21.0' or not Path(onnxruntime_pybind11_state.__file__).resolve().is_relative_to(path.resolve()):
        raise RuntimeError('当前进程已加载其他姿态组件，请重新运行任务。')
    ort.preload_dlls(directory=str(Path(torch.__file__).resolve().parent/'lib'))


def configure(*, force=False):
    global _active,_checked
    if not _missing_dxcore():return None
    try:from .runtime import exclusive_runtime,RuntimeBusyError,validation_context
    except ImportError:from runtime import exclusive_runtime,RuntimeBusyError,validation_context
    # Official environment checks run in a fresh, isolated Python. Once an
    # inference process selected a native DLL it must keep that selection.
    if _active is not None or (_checked and not force):return _active
    try:
        dist=importlib.metadata.distribution('onnxruntime-gpu')
    except importlib.metadata.PackageNotFoundError:
        return None
    if dist.version!='1.22.0':return None
    root=locate()
    devices=validation_context(sys.executable)
    key='\0'.join((str(sorted(devices.items())),str(sys.getwindowsversion().build),
                  os.environ.get('CUDA_VISIBLE_DEVICES','')))
    host=hashlib.sha256(key.encode()).hexdigest()[:20]
    base_dir=Path(dist.locate_file('onnxruntime/capi'))
    base={name:_stamp(base_dir/name) for name in ('onnxruntime.dll','onnxruntime_pybind11_state.pyd')
          if (base_dir/name).is_file()}
    lock_root=root.parent/('.ort-cache-'+SHA256[:12]) if root else None
    marker=lock_root/('verified-'+host+'.json') if lock_root else None
    record=(read_json(marker,{}) or {}) if marker else {}
    if not force and base and record.get('base')==base and record.get('native'):
        _checked=True
        return None
    if force or not base or record.get('base')!=base:
        ok,error=_probe(_DEFAULT_PROBE)
        if ok:
            if marker and record:
                atomic_json(marker,dict(base=base,native=True))
            _checked=True
            return None
        lower=error.lower()
        if 'onnxruntime_pybind11_state' not in lower or 'dll' not in lower:
            raise RuntimeError('默认姿态组件导入失败。'+error[-700:])
    if root is None:
        raise CompatibilityError('本机缺少 DXCore，默认姿态组件导入失败。请安装 10 号旧版 Windows 兼容包，再检查环境。')
    deadline=time.monotonic()+90
    while True:
        try:
            with exclusive_runtime('ort-compat',root=lock_root):
                path=_verified_site(root,host,force,base)
            break
        except RuntimeBusyError:
            if time.monotonic()>deadline:raise CompatibilityError('兼容组件仍在检查，请稍后重试。')
            time.sleep(.25)
        except (OSError,ValueError,RuntimeError,zipfile.BadZipFile) as exc:
            raise CompatibilityError(str(exc)) from exc
    if 'onnxruntime' in sys.modules and not Path(sys.modules['onnxruntime'].__file__).resolve().is_relative_to(path.resolve()):
        raise CompatibilityError('当前进程已加载其他姿态组件，请重新运行任务。')
    if str(path) not in sys.path:sys.path.insert(0,str(path))
    try:_load(path)
    except (ImportError,OSError,RuntimeError) as exc:
        sys.path.remove(str(path))
        raise CompatibilityError(str(exc)) from exc
    _checked=True
    _active={'version':'1.21.0','reason':'missing_dxcore','wheel_sha256':SHA256}
    return _active
