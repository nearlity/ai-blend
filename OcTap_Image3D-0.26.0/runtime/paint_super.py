"""Local RealESRGAN x4-plus view upsampling, without photo-detail injection.

Checkpoint-compatible RRDB forward graph (ESRGAN / Real-ESRGAN). Only the
validated x4-plus architecture is supported; no dynamic code or downloads.
"""
from pathlib import Path
import time


def network():
    import torch
    from torch import nn
    from torch.nn import functional as F
    conv=lambda a,b:nn.Conv2d(a,b,3,padding=1)
    class Dense(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(1,6):setattr(self,'conv'+str(i),conv(64+32*(i-1),64 if i==5 else 32))
        def forward(self,x):
            values=[x]
            for i in range(1,5):values.append(F.leaky_relu(getattr(self,'conv'+str(i))(torch.cat(values,1)),.2))
            return x+.2*self.conv5(torch.cat(values,1))
    class Block(nn.Module):
        def __init__(self):
            super().__init__();self.rdb1=Dense();self.rdb2=Dense();self.rdb3=Dense()
        def forward(self,x):return x+.2*self.rdb3(self.rdb2(self.rdb1(x)))
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.conv_first=conv(3,64);self.body=nn.Sequential(*[Block() for _ in range(23)])
            for key in ('conv_body','conv_up1','conv_up2','conv_hr'):setattr(self,key,conv(64,64))
            self.conv_last=conv(64,3)
        def forward(self,x):
            x=self.conv_first(x);x=x+self.conv_body(self.body(x))
            for key in ('conv_up1','conv_up2'):x=F.leaky_relu(getattr(self,key)(F.interpolate(x,scale_factor=2,mode='nearest')),.2)
            return self.conv_last(F.leaky_relu(self.conv_hr(x),.2))
    return Net()


def views(runtime,directory,records):
    import hashlib
    path=Path(runtime)/'models/realesrgan/RealESRGAN_x4plus.pth'
    if not path.is_file():return dict(applied=False,reason='local RealESRGAN x4-plus not installed; native Paint retained')
    expected='4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('RealESRGAN 权重校验失败')
    import torch
    import numpy as np
    from PIL import Image
    started=time.monotonic();device='cuda' if torch.cuda.is_available() else 'cpu'
    model=network();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['params_ema'],strict=True)
    model.eval().to(device)
    if device=='cuda':model.half()
    count=0
    try:
        with torch.inference_mode():
            for record in records:
                for prefix in ('paint','mr'):
                    source=Path(directory)/f'{prefix}-{record["index"]}.png'
                    if not source.is_file():continue
                    pixels=np.asarray(Image.open(source).convert('RGB'),np.float32)/255
                    x=torch.from_numpy(pixels.transpose(2,0,1).copy())[None].to(device)
                    if device=='cuda':x=x.half()
                    y=model(x).clamp(0,1)[0].permute(1,2,0).float().cpu().numpy()
                    Image.fromarray(np.uint8(np.round(y*255))).save(Path(directory)/('super-'+source.name))
                    count+=1;print('PAINT_SUPER_VIEW',count,len(records)*2,flush=True)
    finally:
        del model
        if device=='cuda':torch.cuda.empty_cache()
    return dict(applied=True,model='RealESRGAN_x4plus',sha256=expected,views=count,scale=4,
                seconds=time.monotonic()-started,photo_overlay=False,raw_frames_unchanged=True)
