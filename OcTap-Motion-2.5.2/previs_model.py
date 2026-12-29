"""Optional DA3 Base camera observations, isolated from Blender and video models."""
from pathlib import Path
import sys


def locate():
    try:
        from .runtime import runtime_root
        from .storage import data_root,read_json
    except ImportError:
        from runtime import runtime_root
        from storage import data_root,read_json
    configured=read_json(data_root()/'runtime-config.json',{}).get('camera_root')
    candidates=[Path(configured)] if configured else sorted((runtime_root().parents[1]/'camera').glob('*'),reverse=True)
    return next((p for p in candidates if (p/'camera-resource.json').is_file()),None)


def validate(resource,cancel=lambda:None):
    try:from .storage import read_json,file_hash
    except ImportError:from storage import read_json,file_hash
    root=Path(resource);record=read_json(root/'camera-resource.json',{})
    if record.get('model')!='DA3-BASE':raise ValueError('相机资源版本无效')
    required={'model.safetensors','source/depth_anything_3/configs/da3-base.yaml','deps/addict/__init__.py'}
    if not required.issubset(record.get('files',{})):raise ValueError('相机资源不完整')
    for name,digest in record['files'].items():
        cancel();path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path)!=digest:raise ValueError('相机资源校验失败')
    return record


def load_model(resource,cancel=lambda:None):
    import torch
    root=Path(resource);validate(root,cancel)
    sys.path[:0]=[str(root/'source'),str(root/'deps')]
    from depth_anything_3.cfg import create_object,load_config
    from safetensors.torch import load_file
    model=create_object(load_config(str(root/'source/depth_anything_3/configs/da3-base.yaml')))
    weights={k.removeprefix('model.'):v for k,v in load_file(str(root/'model.safetensors')).items()};state=model.state_dict()
    # HF safetensors omits duplicate aliases of the shared LayerNorm.
    for key in state:
        if key not in weights:
            alias=next((other for other in weights if other in state and state[other].data_ptr()==state[key].data_ptr()),None)
            if alias is None:raise ValueError('相机模型参数不完整')
            weights[key]=weights[alias]
    model.load_state_dict(weights,strict=True);del weights
    model=model.eval().cuda();torch.set_num_threads(4)
    return model


def infer(video_path,target,resource,cancel=lambda:None):
    return infer_with_model(video_path,target,load_model(resource,cancel),cancel)


def infer_with_model(video_path,target,model,cancel,*,indices=None):
    import cv2,numpy as np,torch
    from depth_anything_3.utils.io.input_processor import InputProcessor
    cap=cv2.VideoCapture(str(video_path));images=[]
    try:
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps=cap.get(cv2.CAP_PROP_FPS)
        if indices is None and fps > 0 and count/fps > 7.:
            cap.release()
            try:from .previs_depth_sequence import infer as infer_sequence
            except ImportError:from previs_depth_sequence import infer as infer_sequence
            return infer_sequence(video_path,target,model,cancel,count,fps,infer_with_model)
        if indices is None:
            indices=np.unique(np.linspace(0,count-1,min(count,8)).round().astype(int))
        else:
            indices=np.asarray(indices)
            if indices.ndim!=1 or not np.issubdtype(indices.dtype,np.integer) or not 1<=len(indices)<=8:
                raise ValueError('深度复测需要 1–8 个原片帧')
            indices=np.unique(indices)
        if not len(indices) or indices[0]<0 or indices[-1]>=count:
            raise ValueError('相机采样帧超出原片')
        for i in indices:
            cancel();cap.set(cv2.CAP_PROP_POS_FRAMES,int(i));ok,img=cap.read()
            if not ok:raise ValueError('相机采样帧无法读取')
            images.append(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    finally:cap.release()
    x,_,_=InputProcessor()(images,process_res=504,num_workers=1,sequential=True)
    if x.ndim==4:x=x[None]
    cancel()
    # DA3's small scripted camera-matrix operations can trigger a long NVRTC
    # compilation on a later shot. Run their existing operators directly.
    try:from .compute_devices import native_cuda_bf16
    except ImportError:from compute_devices import native_cuda_bf16
    precision = torch.bfloat16 if native_cuda_bf16(torch) else torch.float16
    with torch.inference_mode(), torch.jit.optimized_execution(False), torch.autocast('cuda', dtype=precision):
        result=model(x.cuda(),ref_view_strategy='first',infer_gs=False)
    cancel();values={k:v.float().cpu().numpy()[0] for k,v in result.items() if isinstance(v,torch.Tensor)}
    values.update(indices=indices,original_hw=np.array(images[0].shape[:2]),processed_hw=np.array(x.shape[-2:]))
    # A killed worker can leave a truncated ZIP. Only completed observations
    # are visible to a subsequent job resume.
    target=Path(target)
    partial=target.with_suffix('.npz.partial')
    try:
        with partial.open('wb') as stream:
            np.savez_compressed(stream,**values)
        cancel()
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
