"""Own the FLUX process; cancel/failure never applies a partial texture."""
import json
import os
from pathlib import Path
import time
try:
    from . import linked_runtime, mesh_asset
    from .transport import ProcessTransport
except ImportError:
    import linked_runtime, mesh_asset
    from transport import ProcessTransport


def catalog(root):
    paths=linked_runtime.bindings(root,'flux')
    name='flux_diffusers_catalog.json' if 'model' in paths else 'flux_catalog.json'
    return json.loads(Path(__file__).with_name(name).read_text(encoding='utf8'))


def verify(root, full=False, cancel=lambda:False):
    data=catalog(root)
    return linked_runtime.verify(root,'flux',data,full=full,cancel=cancel)


def run(manifest,directory,settings,*,cancel=lambda:False,progress=lambda *_:None):
    manifest=mesh_asset.no_links(manifest);directory=mesh_asset.no_links(directory)
    if directory.exists() and any(directory.iterdir()):raise ValueError('FLUX 需要新的输出目录')
    directory.mkdir(parents=True,exist_ok=True)
    paths=verify(settings['flux_root'])
    before=mesh_asset.read_asset(manifest)
    if not all(m.get('textures',{}).get('base_color') for m in before['materials']):
        raise ValueError('请先绘制贴图，再增强贴图')
    request=directory/'request.json'
    request.write_text(json.dumps(dict(manifest=str(manifest),output=str(directory/'flux'),settings=settings)),encoding='utf8')
    env={k:v for k,v in os.environ.items() if not k.upper().startswith('PYTHON')}
    env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    command=[str(paths['python']/'venv/Scripts/python.exe'),'-B',str(Path(__file__).with_name('flux_inference.py')),str(request)]
    instance=ProcessTransport(command,cwd=str(directory),env=env)
    started=last=time.monotonic();buffer='';tail=''
    detail='校验 FLUX 资源'
    try:
        with (directory/'stdout.log').open('wb') as stdout,(directory/'stderr.log').open('wb') as stderr:
            while True:
                if cancel():raise InterruptedError('增强贴图已取消，原贴图保留')
                if time.monotonic()-started>2400:raise TimeoutError('增强贴图超时')
                out,err,code=instance.poll();stdout.write(out);stderr.write(err);stdout.flush();stderr.flush()
                tail=(tail+err.decode('utf8',errors='replace'))[-3000:];buffer+=out.decode('utf8',errors='replace')
                while '\n' in buffer:
                    line,buffer=buffer.split('\n',1)
                    if line.startswith('FLUX_STAGE '):
                        stage=line[11:];detail='FLUX · '+stage
                        progress('appearance',dict(detail=detail,flux_phase=stage));last=time.monotonic()
                if time.monotonic()-last>5:
                    progress('appearance',dict(detail=detail,elapsed_seconds=time.monotonic()-started));last=time.monotonic()
                if code is not None and instance.output_closed:
                    if code:raise RuntimeError('FLUX 增强失败：'+tail)
                    break
                time.sleep(.04)
    finally:instance.close()
    receipt=mesh_asset.json_file(directory/'flux/result.json')
    result=mesh_asset.no_links(receipt['output_manifest'])
    if receipt.get('status')!='PASS' or not result.is_relative_to(directory):raise ValueError('FLUX 结果无效')
    after=mesh_asset.read_asset(result)
    if any(before['digests'][k]!=after['digests'][k] for k in ('geometry','topology','uv')):
        raise ValueError('增强改变了模型或 UV')
    if cancel():raise InterruptedError('增强贴图已取消')
    return result
