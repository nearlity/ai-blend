"""Pinned TRELLIS.2 resources with explicit shared CUDA/decoder bindings."""
import json
from pathlib import Path
try:
    from . import linked_runtime
except ImportError:
    import linked_runtime
HERE=Path(__file__).resolve().parent
PROVIDER='PyTorchCUDA'
def catalog():
    return json.loads((HERE/'trellis2_catalog.json').read_text(encoding='utf8'))
def catalog_for_root(root=None):
    digest=linked_runtime.digest(HERE/'trellis2_catalog.json')
    return catalog(),digest,digest
def paths(root): return linked_runtime.bindings(root,'trellis2')
def python_path(root): return paths(root)['python']/'venv/Scripts/python.exe'
def verify_runtime(root,full=False,depth_model='generate',metadata_only=False,cancel=lambda:False,progress=None):
    data,sha,_=catalog_for_root(root)
    linked_runtime.verify(root,'trellis2',data,full=full and not metadata_only,cancel=cancel,progress=progress)
    m=data['model']
    return dict(ready=True,runtime_root=str(root),python=str(python_path(root)),backend='trellis2',provider=PROVIDER,
        model_id=m['id'],model_revision=m['revision'],model_sha256=m['sha256'],catalog_sha256=sha,requirements_sha256=sha)
def metadata_status(root):
    issues=[];python=''
    try:
        verify_runtime(root,metadata_only=True);python=str(python_path(root))
    except (OSError,ValueError,KeyError) as exc: issues.append(str(exc))
    return dict(runtime_root=str(root),python=python,provider=PROVIDER,backend='trellis2',scan_kind='metadata_and_file_size',
        depth=dict(state='invalid' if issues else 'installed',installed=not issues,verified=False,issues=issues,
        label='需检查' if issues else '已安装',verified_at=None))
def prepare_runtime(root,progress=lambda *_:None,cancel=lambda:False,**kwargs):
    return verify_runtime(root,full=True,cancel=cancel,progress=progress)
