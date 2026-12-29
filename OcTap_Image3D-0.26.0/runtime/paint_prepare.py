"""Install the pinned legacy Paint ZIP; reuse the separately installed Hunyuan Python."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import time
import zipfile

try:
    from . import prepare, gen_prepare, hunyuan_prepare, data_paths
except ImportError:
    import prepare, gen_prepare, hunyuan_prepare, data_paths

PREFIX = 'runtime-paint-v1/'
MARKER = '.isb-paint-install.json'


def catalog():
    return prepare._read_json(Path(__file__).with_name('paint_catalog.json'), limit=262144)


def artifacts():
    return {PREFIX+e['path']: dict(size=e['size'], sha256=e['sha256']) for e in catalog()['files']}


def validate_bundle(archive):
    expected = artifacts()
    names = archive.namelist()
    allowed = set(expected) | {PREFIX+'文件校验.json', '安装说明.txt'}
    if len(names) != len(set(n.casefold() for n in names)) or set(names) != allowed:
        raise ValueError('Paint 离线包成员不匹配')
    for entry in archive.infolist():
        gen_prepare._relative(entry.filename)
        if stat.S_ISLNK(entry.external_attr >> 16):
            raise ValueError('Paint 离线包不能包含链接')
        limit = expected.get(entry.filename, {}).get('size')
        if limit is not None and entry.file_size != limit:
            raise ValueError('Paint 离线包文件大小不符：'+entry.filename)
        if limit is None and entry.file_size > 262144:
            raise ValueError('Paint 离线包说明过大')
    if json.loads(archive.read(PREFIX+'文件校验.json')) != catalog():
        raise ValueError('Paint 离线包校验清单不匹配')
    return expected


def probe(root, hunyuan_root):
    """Check the actual target interpreter, Paint imports and a small CUDA operation."""
    hunyuan_root = Path(hunyuan_root).absolute()
    hunyuan_prepare.verify_runtime(hunyuan_root, metadata_only=True)
    code = '''import sys,json,torch,numpy,scipy,cv2,diffusers,transformers,accelerate,safetensors
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from hy3dgen.texgen.hunyuanpaint.pipeline import HunyuanPaintPipeline
from hy3dgen.texgen.hunyuanpaint.unet.modules import UNet2p5DConditionModel
from hy3dgen.texgen.utils.dehighlight_utils import Light_Shadow_Remover
assert torch.cuda.is_available(), '需要兼容 NVIDIA 显卡及驱动'
x=torch.ones(4,device='cuda'); assert float(x.sum().item())==4
print(json.dumps(dict(python=sys.executable,prefix=sys.prefix,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),paint_imports=True,cuda_operation=True)))
'''
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    completed = subprocess.run([str(hunyuan_prepare.python_path(hunyuan_root)), '-I', '-B', '-c', code,
                                str(Path(root)/'source')], env=env, capture_output=True, timeout=180,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if completed.returncode:
        raise RuntimeError('Paint 环境检查失败：'+completed.stderr.decode('utf8', errors='replace')[-2500:])
    result = json.loads(completed.stdout.decode('utf8').strip().splitlines()[-1])
    if Path(result['prefix']).resolve() != (hunyuan_root/'venv').resolve():
        raise ValueError('Paint 使用的 Python 环境不符')
    return result


def install(root, hunyuan_root, bundle=None, *, verify_only=False, progress=lambda **kw: None, cancel=lambda: False):
    root = Path(root).absolute(); gen_prepare._no_links(root)
    specs = artifacts()
    marker = dict(owner='image-scene-builder-paint-v1', catalog_sha256=prepare._sha256(Path(__file__).with_name('paint_catalog.json')))
    # A missing dependency fails before creating or changing the Paint directory.
    hunyuan_prepare.verify_runtime(Path(hunyuan_root), metadata_only=True)
    archive = zipfile.ZipFile(bundle) if bundle else None
    try:
        if archive: validate_bundle(archive)
        if not verify_only:
            if not archive: raise ValueError('缺少 06 Paint 离线资源包')
            if root.exists() and any(root.iterdir()) and not (root/MARKER).exists():
                raise ValueError('Paint 目标非空且不属于本次安装，请换一个保存位置')
            if (root/MARKER).exists() and prepare._read_json(root/MARKER) != marker:
                raise ValueError('Paint 安装目录身份不匹配')
            root.mkdir(parents=True, exist_ok=True)
            data_paths.atomic_json(root/MARKER, marker)
        elif not root.is_dir():
            raise ValueError('Paint 目录不存在')
        total = sum(v['size'] for v in specs.values()); completed = 0
        with prepare._prepare_lock(root):
            needed = sum(s['size'] for n,s in specs.items() if not (root/n[len(PREFIX):]).is_file())
            if not verify_only and shutil.disk_usage(root).free < needed + 256*1024**2:
                raise ValueError('空间不足，无法安装 Paint')
            for name, spec in specs.items():
                prepare._cancelled(cancel)
                target = root/str(gen_prepare._relative(name[len(PREFIX):])); gen_prepare._no_links(target)
                valid = False
                if target.is_file():
                    try: gen_prepare._check_file(target, spec, full=True, cancel=cancel); valid = True
                    except (OSError, ValueError, RuntimeError):
                        if verify_only: raise
                if not valid:
                    if verify_only: raise ValueError('Paint 文件缺失：'+name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    pending = target.with_name('.'+target.name+'.isb-paint-part'); gen_prepare._no_links(pending)
                    try:
                        digest = hashlib.sha256(); count = 0
                        with archive.open(name) as source, pending.open('wb') as dest:
                            while chunk := source.read(4*1024**2):
                                prepare._cancelled(cancel); digest.update(chunk); dest.write(chunk); count += len(chunk)
                                progress(detail='安装 Paint 模型', completed=completed+count, total=total)
                            dest.flush(); os.fsync(dest.fileno())
                        if count != spec['size'] or digest.hexdigest() != spec['sha256']:
                            raise ValueError('Paint 文件校验失败：'+name)
                        pending.replace(target)
                    finally: pending.unlink(missing_ok=True)
                completed += spec['size']
                progress(detail='检查 Paint 文件' if verify_only else '安装 Paint 模型', completed=completed, total=total)
            progress(detail='检查 Paint 依赖与显卡', completed=total, total=total)
            result = probe(root, hunyuan_root)
            return dict(status='PASS', root=str(root), files=len(specs), verify_only=verify_only,
                        dependency=result, verified_at=time.time())
    finally:
        if archive: archive.close()


class Installer:
    """One owned process tree, polled by Blender without blocking its UI."""
    def __init__(self, python, root, hunyuan_root, logs, bundle=None, verify_only=False):
        try:from .transport import ProcessTransport
        except ImportError:from transport import ProcessTransport
        logs=Path(logs);gen_prepare._no_links(logs);logs.mkdir(parents=True,exist_ok=False)
        temp=logs/'temp';temp.mkdir()
        env=dict(os.environ,TEMP=str(temp),TMP=str(temp),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
        command=[str(python),'-X','utf8','-E','-s','-B',str(Path(__file__)), '--root',str(root),'--hunyuan-root',str(hunyuan_root)]
        if bundle:command+=['--bundle',str(bundle)]
        if verify_only:command.append('--verify-only')
        self.process=ProcessTransport(command,cwd=str(logs),env=env)
        self.stdout=(logs/'stdout.log').open('wb');self.stderr=(logs/'stderr.log').open('wb')
        self.buffer='';self.tail='';self.result=None;self.progress={};self.started=time.monotonic()
        self.logs=logs;self.root=Path(root).absolute()
        data_paths.atomic_json(logs/'process.json',dict(pid=self.process.pid,command=command,owned=True))

    def poll(self):
        out,err,code=self.process.poll();self.stdout.write(out);self.stderr.write(err)
        self.stdout.flush();self.stderr.flush();self.tail=(self.tail+err.decode('utf8',errors='replace'))[-2500:]
        self.buffer+=out.decode('utf8',errors='replace')
        if len(self.buffer)>65536:raise ValueError('Paint 安装输出过长')
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            if not line.strip():continue
            value=json.loads(line)
            if value.pop('event',None)=='result':self.result=value
            else:self.progress=value
        if time.monotonic()-self.started>1800:raise TimeoutError('Paint 安装超时')
        if code is not None and self.process.output_closed:
            if code or not self.result or self.result.get('status')!='PASS':
                raise RuntimeError('Paint 安装失败：'+self.tail)
            if Path(self.result['root']).absolute()!=self.root:raise ValueError('Paint 安装返回路径不匹配')
            data_paths.atomic_json(self.logs/'result.json',self.result)
            return self.result
        return None

    def close(self):
        self.process.close();self.stdout.close();self.stderr.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True); parser.add_argument('--hunyuan-root', required=True)
    parser.add_argument('--bundle'); parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    last = [0.]
    def progress(**event):
        now = time.monotonic()
        if now-last[0] > .2 or event.get('completed') == event.get('total'):
            print(json.dumps(dict(event='progress', **event), ensure_ascii=False), flush=True); last[0] = now
    result = install(args.root, args.hunyuan_root, args.bundle, verify_only=args.verify_only, progress=progress)
    print(json.dumps(dict(event='result', **result), ensure_ascii=False), flush=True)
