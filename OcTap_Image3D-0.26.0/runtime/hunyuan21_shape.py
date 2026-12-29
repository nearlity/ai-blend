"""Official Hunyuan 2.1 single-image shape model with staged CUDA residency."""
import json
import hashlib
import sys
from pathlib import Path

QUALITY = {'FAST': (25, 256), 'HIGH': (50, 384), 'ULTRA': (50, 512)}
FILES = {'config.yaml': (2078, 'a9e9b66f0163a9b827d730633ac88f47fcc8e3071dcbb9ee12d88ef7537c5c6e'),
    'model.fp16.ckpt': (7366389768, '6b519fc7242f78e9b5f47ea4d55668fe3d944a2d27332f4ca68d29a6ff603f5e')}


def configuration(root):
    root = Path(root)
    path = root/'hunyuan21_runtime.json'
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf8'))
    if data.get('version') != 1:
        raise ValueError('Hunyuan 2.1 资源配置无效')
    for name in ('source', 'model'):
        value = Path(data[name])
        data[name] = value if value.is_absolute() else root/value
    for name,(size,sha) in FILES.items():
        file=data['model']/name
        if not file.is_file() or file.stat().st_size!=size:
            raise ValueError('Hunyuan 2.1 文件缺失或大小不符：'+str(file))
    data.update(revision='0b94677654c57bb9a6b6845cd7b704ccf551d327',sha256=FILES['model.fp16.ckpt'][1])
    return data


def identity(root):
    data=configuration(root)
    if not data:raise ValueError('Hunyuan 2.1 单图资源未连接')
    return dict(id='tencent/Hunyuan3D-2.1',revision=data['revision'],sha256=data['sha256'])


def load(root):
    import torch
    import yaml
    from accelerate import init_empty_weights
    data = configuration(root)
    if not data:
        raise ValueError('没有连接 Hunyuan 2.1 单图模型')
    for name,(size,sha) in FILES.items():
        digest=hashlib.sha256()
        with (data['model']/name).open('rb') as stream:
            while chunk:=stream.read(16<<20):digest.update(chunk)
        if digest.hexdigest()!=sha:raise ValueError('Hunyuan 2.1 文件校验失败：'+name)
    sys.path.insert(0, str(data['source']))
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dshape.utils import instantiate_from_config
    config = yaml.safe_load((data['model']/'config.yaml').read_text(encoding='utf8'))
    checkpoint = torch.load(data['model']/'model.fp16.ckpt', mmap=True, map_location='cpu', weights_only=True)
    modules = {}
    for name in ('model', 'conditioner'):
        with init_empty_weights():
            module = instantiate_from_config(config[name])
        module.load_state_dict(checkpoint[name], strict=True, assign=True)
        modules[name] = module.eval().requires_grad_(False)
    # The upstream VAE has analytic, non-persistent buffers, so initialize those
    # normally rather than leaving them as meta tensors.
    vae = instantiate_from_config(config['vae'])
    vae.load_state_dict(checkpoint['vae'], strict=False)
    modules['vae'] = vae.half().eval().requires_grad_(False)
    del checkpoint

    class StagedPipeline(Hunyuan3DDiTFlowMatchingPipeline):
        def encode_cond(self, *args, **kwargs):
            self.conditioner.to('cuda')
            try:
                return super().encode_cond(*args, **kwargs)
            finally:
                self.conditioner.cpu()
                torch.cuda.empty_cache()

        def _export(self, *args, **kwargs):
            self.model.cpu()
            torch.cuda.empty_cache()
            self.vae.to('cuda')
            try:
                return super()._export(*args, **kwargs)
            finally:
                self.vae.cpu()
                torch.cuda.empty_cache()

    pipe = StagedPipeline(**modules, device='cpu', dtype=torch.float16,
        scheduler=instantiate_from_config(config['scheduler']),
        image_processor=instantiate_from_config(config['image_processor']))
    pipe.device = torch.device('cuda')
    def on_sample(module, args):
        module.to('cuda')
    pipe.model.register_forward_pre_hook(on_sample)
    return pipe, data
