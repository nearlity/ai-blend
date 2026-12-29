"""Resource destinations, trusted verification receipts and background file checks."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

if not __package__:sys.path.insert(0,str(Path(__file__).resolve().parent))
try:
    from . import offline_packages as packages, offline_install
    from .storage import data_root,read_json,atomic_json
except ImportError:
    import offline_packages as packages,offline_install
    from storage import data_root,read_json,atomic_json

# Public Motion download entry, verified from octap.cn's offline-resources.txt.
DOWNLOAD_URL='https://pan.baidu.com/s/1uAzBktvkCaZta_CZviAHRA?pwd=nyqm'
DOWNLOAD_PAGE='https://octap.cn/plugins/motion'
BUNDLES=packages.NUMBERED


def destination(prefs,paths):
    value=getattr(prefs,'install_root','')
    if value and Path(value)!=Path.home()/'Documents/OcTap-AI':return str(Path(value).expanduser())
    for key in ('video','hands','text','library',*packages.SUPPLEMENTS):
        root=Path(paths.get(key,''))
        if root.parent.parent.name=='components':return str(root.parent.parent.parent)
    return value or str(Path.home()/'Documents/OcTap-AI')


def remember(package,path):
    """Persist only catalog-approved manifests, never trust a component's own claims."""
    if package.get('manifest_path'):
        raw = packages.no_links(package['manifest_path']).read_bytes()
    else:
        with packages.open_archive(package['path'],package.get('member')) as archive:raw=archive.read('manifest.json')
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=package['manifest_sha256']:raise packages.PackageError('资源包已改变')
    if not any(r['manifest_sha256']==digest and r['feature']==package['feature'] for r in packages.catalog()):return
    folder=data_root()/'offline/manifests';folder.mkdir(parents=True,exist_ok=True)
    (folder/(digest+'.json')).write_bytes(raw)
    records=read_json(data_root()/'offline/components.json',{}) or {}
    records[str(Path(path).resolve())]=dict(feature=package['feature'],manifest=digest)
    atomic_json(data_root()/'offline/components.json',records)


def verify(feature,path,progress=lambda *a:None,cancelled=lambda:False):
    root=packages.no_links(path);root=root.parent if root.is_file() else root
    record=(read_json(data_root()/'offline/components.json',{}) or {}).get(str(Path(path).resolve()),{})
    digest=record.get('manifest','')
    trusted=any(r['manifest_sha256']==digest and r['feature']==feature for r in packages.catalog())
    if not trusted:
        offline_install.validate_layout(feature,root)
        return dict(state='basic',message='基础检查通过',files=0)
    raw=(data_root()/'offline/manifests'/(digest+'.json')).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('校验清单已改变，请重新选择资源包')
    manifest=json.loads(raw);rows=manifest['files'];total=sum(r['bytes'] for r in rows) or 1;done=0
    for row in rows:
        if cancelled():raise InterruptedError('已取消校验')
        relative=packages.relative(row['path']);file=packages.no_links(root/relative)
        if not file.is_file() or file.stat().st_size!=row['bytes']:raise ValueError('文件缺失或大小不符：'+relative)
        checksum=hashlib.sha256()
        with file.open('rb') as handle:
            while block:=handle.read(4*1024**2):
                if cancelled():raise InterruptedError('已取消校验')
                checksum.update(block);done+=len(block);progress(done/total,relative)
        if checksum.hexdigest()!=row['sha256']:raise ValueError('文件校验失败：'+relative)
    return dict(state='verified',message='文件校验通过',files=len(rows))


def run(job_path):
    job_path=Path(job_path);job=read_json(job_path,{});folder=job_path.parent
    feature=job['feature'];path=job['path'];start=time.monotonic();last=[0.]
    def progress(fraction,name):
        if time.monotonic()-last[0]>.2:
            atomic_json(folder/'progress.json',dict(message='正在校验'+packages.FEATURES[feature][0],progress=fraction,progress_known=True))
            last[0]=time.monotonic()
    try:
        result=verify(feature,path,progress,lambda:(folder/'cancel').exists() or (folder/'cancel.request').exists())
        result.update(ok=True,elapsed_s=round(time.monotonic()-start,2))
    except (OSError,ValueError,RuntimeError,InterruptedError) as exc:
        result=dict(ok=False,state='cancelled' if isinstance(exc,InterruptedError) else 'failed',message=str(exc))
    checks=read_json(data_root()/'offline/checks.json',{}) or {};checks[feature]=dict(result,path=path)
    atomic_json(data_root()/'offline/checks.json',checks);atomic_json(folder/'result.json',result)
    return 0 if result['ok'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    raise SystemExit(run(parser.parse_args().job))
