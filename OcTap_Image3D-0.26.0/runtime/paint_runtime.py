"""Verified local Paint files and a cancellable, owned inference process."""
import json
import os
from pathlib import Path
import time
try:
    from . import mesh_asset
    from .transport import ProcessTransport
except ImportError:
    import mesh_asset
    from transport import ProcessTransport


# A worker-session cache only; never persisted or trusted by installation.
_VERIFIED = {}
ENGINES = ('HUNYUAN20', 'HUNYUAN21', 'PIXAL')
PBR_CHANNELS = ['base_color', 'metallic', 'roughness']


def channels_for(engine):
    return list(PBR_CHANNELS) if engine in ('HUNYUAN21', 'PIXAL') else ['base_color']


def verify(root, *, full=False, cancel=lambda:False, reuse_verified=False, catalog_name='paint_catalog.json', section='files'):
    root=mesh_asset.no_links(root)
    if catalog_name=='paint21_catalog.json' and (root/'models/hunyuan3d-2.1/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.safetensors').is_file():
        catalog_name='paint21_safetensors_catalog.json'
    catalog=mesh_asset.json_file(Path(__file__).with_name(catalog_name))
    files=catalog[section]
    if catalog_name=='pixal_generate_catalog.json':
        try:
            from .pixal_prepare import required_files
        except ImportError:
            from pixal_prepare import required_files
        files=required_files(catalog)
    def identity():
        result=[]
        for entry in files:
            if cancel():raise InterruptedError('Paint 校验已取消')
            path=mesh_asset.relative_file(root,entry['path'])
            if not path.is_file() or path.stat().st_size!=entry['size']:
                raise ValueError('Paint 文件缺失或大小不符：'+entry['path'])
            stat=path.stat()
            result.append((entry['path'],entry['sha256'],entry['size'],stat.st_mtime_ns,stat.st_ctime_ns,stat.st_ino))
        return tuple(result)
    key=os.path.normcase(str(root.resolve()))+'|'+catalog_name+'|'+section
    before=identity()
    if full and reuse_verified and _VERIFIED.get(key)==before:return catalog
    _VERIFIED.pop(key,None)
    for entry in files:
        if cancel():raise InterruptedError('Paint 校验已取消')
        path=mesh_asset.relative_file(root,entry['path'])
        if not path.is_file() or path.stat().st_size!=entry['size']:
            raise ValueError('Paint 文件缺失或大小不符：'+entry['path'])
        if full:
            import hashlib
            digest=hashlib.sha256()
            with path.open('rb') as stream:
                while chunk:=stream.read(4*1024*1024):
                    if cancel():raise InterruptedError('Paint 校验已取消')
                    digest.update(chunk)
            if digest.hexdigest()!=entry['sha256']:raise ValueError('Paint 文件校验失败：'+entry['path'])
    if full:
        if before!=identity():raise ValueError('Paint 文件在校验期间发生变化，请重试')
        if len(_VERIFIED)>=8:_VERIFIED.clear()
        _VERIFIED[key]=before
    return catalog


def verify_engine(engine, settings, *, full=False, cancel=lambda:False, reuse_verified=False):
    """Check the resources of one Paint engine; returns the roots it uses."""
    if engine=='HUNYUAN20':
        root=Path(settings['paint_root'])
        verify(root,full=full,cancel=cancel,reuse_verified=reuse_verified)
        return [root]
    if engine=='HUNYUAN21':
        root=Path(settings['paint21_root'])
        verify(root,full=full,cancel=cancel,reuse_verified=reuse_verified,catalog_name='paint21_catalog.json')
        return [root]
    if engine=='PIXAL':
        pixal=Path(settings['pixal_root']);encoder=Path(settings['pixal_encoder_root'])
        verify(pixal,full=full,cancel=cancel,reuse_verified=reuse_verified,catalog_name='pixal_texture_catalog.json',section='pixal')
        verify(encoder,full=full,cancel=cancel,reuse_verified=reuse_verified,catalog_name='pixal_texture_catalog.json',section='encoder')
        return [pixal,encoder]
    raise ValueError('未知 Paint 引擎')


def _command(engine,settings,manifest,directory,seed,resolution,preserve):
    here=Path(__file__).parent
    if engine=='HUNYUAN20':
        command=[str(settings['paint_python']),'-B',str(here/'paint_inference.py'),
                 '--runtime',str(settings['paint_root']),'--manifest',str(manifest),'--output',str(directory/'paint'),
                 '--seed',str(seed),'--resolution',str(resolution),'--preserve-front',str(preserve)]
        if settings.get('delight',True):command.append('--delight')
        return command
    if engine=='HUNYUAN21':
        return [str(settings['paint_python']),'-B',str(here/'paint21_inference.py'),
                '--runtime',str(settings['paint21_root']),'--manifest',str(manifest),'--output',str(directory/'paint'),
                '--seed',str(seed),'--resolution',str(resolution),'--preserve-front',str(preserve)]
    return [str(settings['pixal_python']),'-B',str(here/'pixal_texture_inference.py'),
            '--pixal-runtime',str(settings['pixal_root']),'--trellis-runtime',str(settings['pixal_encoder_root']),
            '--manifest',str(manifest),'--output',str(directory/'paint'),'--resolution',str(resolution),'--seed',str(seed)]


def run(manifest,directory,settings,*,cancel=lambda:False,progress=lambda stage,detail:None):
    manifest=mesh_asset.no_links(manifest);directory=mesh_asset.no_links(directory)
    engine=settings.get('paint_engine','HUNYUAN20')
    if engine not in ENGINES:raise ValueError('未知 Paint 引擎')
    python=mesh_asset.no_links(settings['pixal_python' if engine=='PIXAL' else 'paint_python'])
    if not python.is_file():raise ValueError('请先配置可用的 Pixal3D 环境' if engine=='PIXAL' else '请先配置可用的 Hunyuan Python 环境')
    if settings.get('channels')!=channels_for(engine) or settings.get('uv_set')!='ISBWorkUV':
        raise ValueError('Paint 仅支持工作 UV 的颜色/材质重绘')
    resolution=int(settings.get('resolution',2048));seed=int(settings.get('seed',12345))
    # Paint owns every feature position. Old saved settings must not re-enable
    # the photographic overlay that duplicated eyes and nostrils.
    preserve=0.
    if resolution not in (512,1024,2048,4096) or not 0<=seed<2**31:raise ValueError('Paint 参数无效')
    if engine!='HUNYUAN20' and resolution==512:raise ValueError('Paint 参数无效')
    if directory.exists() and any(directory.iterdir()):raise ValueError('Paint 需要新的输出目录')
    progress('appearance',dict(detail='校验 Paint 模型',paint_phase='verify'))
    verification_started=time.monotonic()
    roots=verify_engine(engine,settings,full=True,cancel=cancel,reuse_verified=True)
    for runtime in roots:
        runtime=mesh_asset.no_links(runtime)
        if directory.is_relative_to(runtime) or runtime.is_relative_to(directory):raise ValueError('Paint 输出不能覆盖模型目录')
    directory.mkdir(parents=True,exist_ok=True)
    verification_seconds=time.monotonic()-verification_started
    if cancel():raise InterruptedError('Paint 已取消')
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    temporary=directory/'temp';temporary.mkdir();env.update(TEMP=str(temporary),TMP=str(temporary))
    command=_command(engine,settings,manifest,directory,seed,resolution,preserve)
    instance=ProcessTransport(command,cwd=str(directory),env=env)
    started=time.monotonic();last=started;tail='';buffer=''
    try:
        with (directory/'stdout.log').open('wb') as stdout,(directory/'stderr.log').open('wb') as stderr:
            while True:
                if cancel():raise InterruptedError('Paint 已取消，原贴图保持')
                if time.monotonic()-started>(600 if engine=='HUNYUAN20' else 900):raise TimeoutError('Paint 处理超时')
                out,err,code=instance.poll();stdout.write(out);stderr.write(err);stdout.flush();stderr.flush()
                tail=(tail+err.decode('utf8',errors='replace'))[-2500:]
                buffer+=out.decode('utf8',errors='replace')
                while '\n' in buffer:
                    line,buffer=buffer.split('\n',1)
                    labels={'DELIGHT_BEGIN':'去除参考图光照','DELIGHT_COMPLETE':'准备 Paint',
                            'PAINT_LOAD_ARCHITECTURE':'加载 Paint 模型','PAINT_PIPELINE_READY':'重绘六个视角',
                            'PAINT21_LOAD_UNET':'加载 Paint 2.1 模型','PAINT21_LOAD_DINO':'加载 Paint 2.1 模型',
                            'PAINT21_PIPELINE_READY':'重绘六个视角与材质',
                            'PIXAL_TEXTURE_STAGE dual_grid':'编码模型形状','PIXAL_TEXTURE_STAGE shape_encode':'编码模型形状',
                            'PIXAL_TEXTURE_STAGE shape_guides':'编码模型形状','PIXAL_TEXTURE_STAGE condition':'对齐正面图像',
                            'PIXAL_TEXTURE_STAGE texture_flow':'Pixal3D 生成材质','PIXAL_TEXTURE_STAGE texture_decode':'解码材质并烘焙',
                            'PAINT_BAKE_BEGIN':'回投贴图与扩边'}
                    tag=line.strip()
                    if tag.startswith('PAINT21_PIPELINE_READY'):tag='PAINT21_PIPELINE_READY'
                    detail=labels.get(tag)
                    phase={'DELIGHT_BEGIN':'delight','DELIGHT_COMPLETE':'load','PAINT_LOAD_ARCHITECTURE':'load',
                           'PAINT_PIPELINE_READY':'infer','PAINT_BAKE_BEGIN':'bake','PAINT21_LOAD_UNET':'load',
                           'PAINT21_LOAD_DINO':'load','PAINT21_PIPELINE_READY':'infer',
                           'PIXAL_TEXTURE_STAGE dual_grid':'load','PIXAL_TEXTURE_STAGE shape_encode':'load',
                           'PIXAL_TEXTURE_STAGE shape_guides':'load','PIXAL_TEXTURE_STAGE condition':'infer',
                           'PIXAL_TEXTURE_STAGE texture_flow':'infer','PIXAL_TEXTURE_STAGE texture_decode':'bake'}.get(tag)
                    metadata=dict(detail=detail,paint_phase=phase)
                    if line.startswith('PAINT_SUPER_VIEW '):
                        detail='提升 Paint 视图清晰度';metadata=dict(detail=detail,paint_phase='infer')
                    if line.startswith('PAINT_STEP '):
                        values=line.split();detail='Paint 重绘';metadata=dict(detail=detail,paint_phase='infer')
                        if len(values)==3:metadata.update(completed=int(values[1]),total=int(values[2]))
                    if detail:progress('appearance',metadata);last=time.monotonic()
                if time.monotonic()-last>5:
                    progress('appearance',dict(detail='Paint 处理与 UV 回投',elapsed_seconds=time.monotonic()-started));last=time.monotonic()
                if code is not None and instance.output_closed:
                    if code:raise RuntimeError('Paint 失败：'+tail)
                    break
                time.sleep(.03)
        receipt=mesh_asset.json_file(directory/'paint/result.json')
        receipt.setdefault('stage_seconds',{})['resource_verification']=verification_seconds
        (directory/'paint/result.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
        result=mesh_asset.no_links(receipt['output_manifest'])
        if receipt.get('status')!='PASS' or not result.is_relative_to(directory):raise ValueError('Paint 结果无效')
        if cancel():raise InterruptedError('Paint 已取消，原贴图保持')
        mesh_asset.read_asset(result)
        return result
    finally:instance.close()
