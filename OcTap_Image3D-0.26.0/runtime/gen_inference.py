"""Pinned TripoSR in an independent CUDA worker; no downloads or CPU inference.

The optional PyMCubes step runs on CPU. Neural field inference remains CUDA.
Models and native libraries stay alive until the worker process exits.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import types
import uuid

try:
    from . import inference as common
    from . import mesh_asset
    from .errors import JobError
except ImportError:
    import inference as common
    import mesh_asset
    from errors import JobError

PROVIDER='PyTorchCUDA'
LAST_PROVIDER=None
LAST_MODEL=None
_MODELS={}
_RUN_LOCK=threading.Lock()
DEFAULT_PARAMS={'mc_resolution':128,'threshold':25.,'max_faces':100000,
                'foreground_ratio':.85,'chunk_size':8192,'intra_op_threads':8,
                'accelerator':'auto','source_orientation':None,'align_pose':False}


def preload_dependencies():
    import numpy
    import torch
    import PIL.Image
    import mcubes
    import trimesh
    import transformers
    import omegaconf


def parameters(params=None):
    if params is not None and not isinstance(params,dict):
        raise ValueError('生成参数必须为对象')
    if set(params or {})-set(DEFAULT_PARAMS):raise ValueError('未知生成参数')
    result=dict(DEFAULT_PARAMS,**(params or {}))
    if type(result['align_pose']) is not bool:raise ValueError('姿态校正参数无效')
    for key,low,high in [('mc_resolution',32,256),('max_faces',1000,mesh_asset.WORK_FACES),
                         ('chunk_size',1024,65536),('intra_op_threads',1,32)]:
        if type(result[key]) is not int or not low<=result[key]<=high:
            raise ValueError('生成参数超出范围：'+key)
    for key,low,high in [('threshold',.1,100.),('foreground_ratio',.5,.95)]:
        value=result[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
            raise ValueError('生成参数超出范围：'+key)
    orientation=result['source_orientation']
    if orientation is not None and (type(orientation) is not int or not 1<=orientation<=8):
        raise ValueError('图片方向无效')
    if result['accelerator']!='auto':
        raise JobError('PROVIDER_UNAVAILABLE','生成需要 NVIDIA CUDA')
    return result


def prepare_image(image,ratio=.85):
    """Foreground square + margin + gray, retaining the full input mapping."""
    import numpy as np
    from PIL import Image
    rgba=np.asarray(image.convert('RGBA'),dtype=np.uint8)
    h,w=rgba.shape[:2]
    if min(h,w)<2 or h*w>common.MAX_PIXELS:raise ValueError('生成图片尺寸无效')
    yy,xx=np.nonzero(rgba[:,:,3]>0)
    if len(xx)<16:raise ValueError('图片没有可生成的前景')
    x0,y0,x1,y1=int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
    cropped=rgba[y0:y1,x0:x1]
    side=max(cropped.shape[:2]);canvas_side=int(math.ceil(side/ratio))
    left=(canvas_side-cropped.shape[1])//2;top=(canvas_side-cropped.shape[0])//2
    canvas=np.zeros((canvas_side,canvas_side,4),np.uint8)
    canvas[top:top+cropped.shape[0],left:left+cropped.shape[1]]=cropped
    alpha=canvas[:,:,3:4].astype(np.float32)/255.
    rgb=np.rint(canvas[:,:,:3].astype(np.float32)*alpha+127.5*(1-alpha)).astype(np.uint8)
    return Image.fromarray(rgb,'RGB'),{'input_size':[w,h],'foreground_box':[x0,y0,x1,y1],
        'canvas_size':canvas_side,'canvas_offset':[left-x0,top-y0],'foreground_ratio':float(ratio)}


def signed_volume(vertices,faces):
    import numpy as np
    triangles=np.asarray(vertices,dtype=np.float64)[np.asarray(faces,dtype=np.int64)]
    return float(np.sum(np.einsum('ij,ij->i',triangles[:,0],np.cross(triangles[:,1],triangles[:,2])))/6.)


def marching_cubes_numpy(field,threshold=0.,extractor=None):
    """PyMCubes returns XYZ array-index coordinates, unlike torchmcubes ZYX."""
    import numpy as np
    values=np.asarray(field,dtype=np.float32)
    if values.ndim!=3 or min(values.shape)<2 or not np.isfinite(values).all():
        raise ValueError('生成密度场无效')
    if extractor is None:
        import mcubes
        extractor=mcubes.marching_cubes
    vertices,faces=extractor(values,float(threshold))
    vertices=np.asarray(vertices,dtype=np.float32)
    faces=np.asarray(faces,dtype=np.int64)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3 or not len(faces):
        raise ValueError('生成表面为空')
    if not np.isfinite(vertices).all() or faces.min()<0 or faces.max()>=len(vertices):
        raise ValueError('生成表面索引无效')
    # MC winding varies with the density sign. Correct the entire closed mesh,
    # never swap coordinates or randomly drop faces to reach a budget.
    if signed_volume(vertices,faces)<0:faces=faces[:,::-1].copy()
    return vertices,faces


def verify_mc_backend():
    """Independent asymmetric ellipsoid probe for the installed wheel/ABI."""
    import numpy as np
    shape=(45,53,61)
    x,y,z=np.meshgrid(*(np.linspace(0,1,n) for n in shape),indexing='ij')
    center=np.array((.42,.56,.51));radius=np.array((.18,.27,.4))
    field=1-((x-center[0])/radius[0])**2-((y-center[1])/radius[1])**2-((z-center[2])/radius[2])**2
    vertices,faces=marching_cubes_numpy(field)
    vertices=vertices/(np.asarray(shape)-1)
    residual=np.abs(np.sum(((vertices-center)/radius)**2,axis=1)-1)
    volume=signed_volume(vertices,faces)
    expected=4*math.pi*np.prod(radius)/3
    if residual.max()>.05 or abs(volume/expected-1)>.05:
        raise RuntimeError('PyMCubes 轴向或表面方向验证失败')
    return {'max_ellipsoid_residual':float(residual.max()),'relative_volume_error':float(abs(volume/expected-1)),
            'vertices':len(vertices),'faces':len(faces)}


def _install_mc_shim():
    """One fixed compatibility module; upstream then restores XYZ itself."""
    import torch
    existing=sys.modules.get('torchmcubes')
    if existing is not None:
        if not getattr(existing,'_isb_pymcubes',False):
            raise RuntimeError('检测到未锁定的 torchmcubes')
        return
    module=types.ModuleType('torchmcubes');module._isb_pymcubes=True
    def marching_cubes(level,threshold):
        v,f=marching_cubes_numpy(level.detach().cpu().numpy(),threshold)
        # Official MarchingCubeHelper applies [...,[2,1,0]] once afterwards.
        return torch.from_numpy(v[:,[2,1,0]].copy()),torch.from_numpy(f.copy())
    module.marching_cubes=marching_cubes
    sys.modules['torchmcubes']=module


def _environment(info):
    root=Path(info['runtime_root']).resolve()
    if Path(sys.prefix).resolve()!=root/'venv':raise RuntimeError('请使用生成独立环境的 Python')
    if info.get('provider')!=PROVIDER:raise RuntimeError('生成环境没有使用 CUDA')
    for name,version in info['versions'].items():
        if importlib.metadata.version(name)!=version:raise RuntimeError('生成依赖版本发生变化：'+name)
    source=root/'sources/triposr'
    if [Path(p).resolve() for p in info['source_paths']]!=[source] or not source.is_dir():
        raise RuntimeError('生成源码路径无效')
    for field,expected in [('model_path',root/'models/triposr/model.ckpt'),
                           ('config_path',root/'models/triposr/config.yaml'),
                           ('dino_config_path',root/'models/dino/config.json')]:
        if Path(info[field]).resolve()!=expected or not expected.is_file():
            raise RuntimeError('生成资源路径无效：'+field)
    for key,child in [('HF_HOME','hf'),('TORCH_HOME','torch'),('XDG_CACHE_HOME','xdg'),('CUDA_CACHE_PATH','cuda')]:
        path=root/'cache'/child;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'):
        os.environ[key]='1'
    sys.dont_write_bytecode=True
    if str(source) not in sys.path:sys.path.insert(0,str(source))
    return root


def _require_cuda(torch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0]<8:
        raise JobError('PROVIDER_UNAVAILABLE','生成需要 NVIDIA Ampere 或更新显卡（SM80+）')


def _model(info,params,progress,cancel):
    root=_environment(info)
    import torch
    if not Path(torch.__file__).resolve().is_relative_to(root/'venv'):
        raise RuntimeError('生成不能借用其他环境的 Torch')
    _require_cuda(torch);torch.set_num_threads(params['intra_op_threads'])
    key=(str(root),info['model_sha256'])
    if key in _MODELS:
        _MODELS[key].renderer.set_chunk_size(params['chunk_size'])
        return _MODELS[key],True
    common._cancelled(cancel);progress('load_model',{'provider':PROVIDER,'model_id':info['model_id']})
    _install_mc_shim()
    from tsr.system import TSR
    from tsr.models.tokenizers import image as tokenizer
    from omegaconf import OmegaConf
    if not Path(sys.modules[TSR.__module__].__file__).resolve().is_relative_to(root/'sources/triposr'):
        raise RuntimeError('生成加载了错误的源码')
    def local_dino(*args,**kwargs):
        repo=kwargs.get('repo_id',args[0] if args else None)
        name=kwargs.get('filename',args[1] if len(args)>1 else None)
        if repo!='facebook/dino-vitb16' or name!='config.json':
            raise RuntimeError('生成请求了未锁定的外部资源')
        return info['dino_config_path']
    tokenizer.hf_hub_download=local_dino
    config=OmegaConf.load(info['config_path']);OmegaConf.resolve(config)
    model=TSR(config)
    checkpoint=torch.load(info['model_path'],map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint,strict=True);del checkpoint
    common._cancelled(cancel)
    model.eval().to('cuda');model.renderer.set_chunk_size(params['chunk_size'])
    _MODELS[key]=model
    return model,False


def _silhouette_score(points,faces,target,input_size):
    """Exact union of projected triangles at pixel centres, including overflow.

    Row intervals avoid per-pixel Python loops and retain holes/islands. Area
    outside the input image still counts against IoU, rather than being clipped.
    """
    import numpy as np
    w,h=input_size;th,tw=target.shape;longest=max(w,h)
    xy=(points[:,:2]*longest+np.array((w,h))*.5)*np.array((tw/w,th/h))
    tri=xy[faces];low=tri[:,:,1].min(1);high=tri[:,:,1].max(1)
    prefix=np.pad(np.cumsum(target,axis=1,dtype=np.int64),((0,0),(1,0)))
    predicted=intersection=0
    first=int(math.ceil(float(low.min())-.5));last=int(math.ceil(float(high.max())-.5))
    if last-first>4*max(tw,th):return 0.
    for row in range(first,last):
        y=row+.5;p=tri[(low<=y)&(high>y)]
        if not len(p):continue
        a=p;b=np.roll(p,-1,axis=1)
        crossing=(a[:,:,1]>y)!=(b[:,:,1]>y)
        dy=b[:,:,1]-a[:,:,1]
        x=a[:,:,0]+(y-a[:,:,1])*(b[:,:,0]-a[:,:,0])/np.where(crossing,dy,1.)
        left=np.ceil(np.min(np.where(crossing,x,np.inf),axis=1)-.5).astype(np.int64)
        right=np.ceil(np.max(np.where(crossing,x,-np.inf),axis=1)-.5).astype(np.int64)
        valid=right>left;left,right=left[valid],right[valid]
        if not len(left):continue
        order=np.argsort(left);left,right=left[order],right[order]
        reach=np.maximum.accumulate(right)
        starts=np.r_[0,np.flatnonzero(left[1:]>reach[:-1])+1]
        ends=np.r_[starts[1:]-1,len(left)-1]
        begin,finish=left[starts],reach[ends]
        predicted+=int(np.sum(finish-begin))
        if 0<=row<th:
            intersection+=int(np.sum(prefix[row,np.clip(finish,0,tw)]-prefix[row,np.clip(begin,0,tw)]))
    union=predicted+int(target.sum())-intersection
    return intersection/union if union else 0.


def _similarity_alignment(native,faces,mapping,alpha,diagnostics):
    import numpy as np
    from PIL import Image
    w,h=mapping['input_size'];x0,y0,x1,y1=mapping['foreground_box'];longest=max(w,h)
    desired=np.array(((x1-x0)/longest,(y1-y0)/longest))
    destination=np.array((((x0+x1)*.5-w*.5)/longest,(h*.5-(y0+y1)*.5)/longest,0.))
    def candidate(angles):
        x,y,z=np.radians(angles);cx,sx=np.cos(x),np.sin(x);cy,sy=np.cos(y),np.sin(y);cz,sz=np.cos(z),np.sin(z)
        rx=np.array(((1,0,0),(0,cx,-sx),(0,sx,cx)))
        ry=np.array(((cy,0,sy),(0,1,0),(-sy,0,cy)))
        rz=np.array(((cz,-sz,0),(sz,cz,0),(0,0,1)))
        rotation=rz@ry@rx@np.eye(3)[[1,2,0]]
        points=native@rotation.T;low,high=points.min(0),points.max(0);extent=high-low
        if min(extent[:2])<1e-7:raise ValueError('生成物体投影退化')
        scale=float(np.dot(desired,extent[:2])/np.dot(extent[:2],extent[:2]))
        matrix=np.eye(4);matrix[:3,:3]=rotation*scale;matrix[:3,3]=destination-(low+high)*.5*scale
        return native@matrix[:3,:3].T+matrix[:3,3],matrix
    baseline,base_matrix=candidate((0,0,0))
    if alpha is None:return baseline,base_matrix
    alpha=np.asarray(alpha)
    if alpha.shape!=(h,w) or not np.isfinite(alpha).all():raise ValueError('生成轮廓尺寸无效')
    image=Image.fromarray(np.clip(alpha*255,0,255).astype(np.uint8)[::-1])
    def target(size):
        dimensions=(max(1,round(w*size/longest)),max(1,round(h*size/longest)))
        return np.asarray(image.resize(dimensions,Image.Resampling.BOX))[::-1]>=128
    coarse=target(128)
    if not coarse.any():return baseline,base_matrix
    initial=_silhouette_score(baseline,faces,coarse,(w,h));score=initial;angles=np.zeros(3)
    chosen,transform=baseline,base_matrix
    # A bounded camera-pose correction, never nonuniform scaling or per-vertex
    # warping. Small errors in the predicted viewing angle distort box corners.
    if initial<.965:
        for step in (8.,4.,2.,1.):
            for axis in range(3):
                current=angles.copy()
                for direction in (-1,1):
                    trial=current.copy();trial[axis]=np.clip(trial[axis]+direction*step,-15.,15.)
                    points,matrix=candidate(trial)
                    value=_silhouette_score(points,faces,coarse,(w,h))
                    if value>score+.0005:
                        score,angles,chosen,transform=value,trial,points,matrix
    fine=target(256);before=_silhouette_score(baseline,faces,fine,(w,h))
    after=_silhouette_score(chosen,faces,fine,(w,h))
    if after<before+.002:
        chosen,transform,angles,after=baseline,base_matrix,np.zeros(3),before
    diagnostics.update(initial_iou=float(before),aligned_iou=float(after),rotation_degrees=angles.tolist(),
                       projection_resolution=256,method='bounded-global-similarity')
    return chosen,transform


def orient_and_align(vertices,faces,colors,mapping,alpha=None,alignment=None):
    """Fixed TripoSR front (+X) and a global similarity fit to the input box."""
    import numpy as np
    native=np.asarray(vertices,dtype=np.float64)
    faces=np.asarray(faces,dtype=np.int32)
    if native.ndim!=2 or native.shape[1]!=3 or not np.isfinite(native).all() or len(native)<4:
        raise ValueError('生成顶点无效')
    if faces.ndim!=2 or faces.shape[1]!=3 or not len(faces) or faces.min()<0 or faces.max()>=len(native):
        raise ValueError('生成三角面无效')
    # Upstream spherical cameras: native X towards viewer, Y right, Z up.
    points,matrix=_similarity_alignment(native,faces,mapping,alpha,alignment if alignment is not None else {})
    w,h=mapping['input_size'];x0,y0,x1,y1=mapping['foreground_box'];longest=max(w,h)
    uv=np.column_stack(((points[:,0]*longest+w*.5)/w,(points[:,1]*longest+h*.5)/h))
    if signed_volume(points,faces)<0:faces=faces[:,::-1].copy()
    c=np.asarray(colors)
    if c.ndim!=2 or len(c)!=len(points) or c.shape[1] not in (3,4):raise ValueError('生成顶点色无效')
    c=c.astype(np.float32)/(255. if np.issubdtype(c.dtype,np.integer) else 1.)
    if not np.isfinite(c).all():raise ValueError('生成顶点色不是有限数值')
    if c.shape[1]==3:c=np.column_stack((c,np.ones(len(c),np.float32)))
    tri=points[faces]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    front=(normal[:,2]>0).astype(np.uint8)
    return {'vertices':points.astype('<f4'),'faces':faces.astype('<i4'),
            'colors':np.clip(c,0,1).astype('<f4'),'uv':uv.astype('<f4'),'front':front},matrix.tolist()


def _remove_collapsed_faces(mesh):
    """Trimesh may merge coincident MC vertices into zero-area triangles.

    Remove only triangles with exactly zero area; no visible surface, hole
    filling, decimation or arbitrary face deletion is involved.
    """
    import numpy as np
    triangles=np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    keep=np.einsum('ij,ij->i',normals,normals)>0
    removed=int(np.count_nonzero(~keep))
    if removed:
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
    return removed


def _predict(model,image,params,progress,cancel):
    import numpy as np
    import torch
    common._cancelled(cancel);torch.cuda.reset_peak_memory_stats()
    progress('infer_generate',{'provider':PROVIDER})
    started=time.perf_counter()
    with torch.inference_mode():scene_codes=model([image],device='cuda')
    torch.cuda.synchronize();common._cancelled(cancel)
    resolution=params['mc_resolution']
    progress('extract_mesh',{'resolution':resolution,'face_budget':mesh_asset.SOURCE_FACES})
    with torch.inference_mode():
        meshes=model.extract_mesh(scene_codes,True,resolution=resolution,threshold=params['threshold'])
    torch.cuda.synchronize();common._cancelled(cancel)
    if len(meshes)!=1:raise RuntimeError('生成模型返回了错误的物体数量')
    mesh=meshes[0]
    if len(mesh.faces)>mesh_asset.SOURCE_FACES or len(mesh.vertices)>mesh_asset.SOURCE_VERTICES:
        raise ValueError('生成源网格超过高模预算')
    removed=_remove_collapsed_faces(mesh)
    attempts=[{'resolution':resolution,'faces':len(mesh.faces),'collapsed_faces_removed':removed}]
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError('生成表面未闭合，请尝试其他图片')
    result=(np.asarray(mesh.vertices),np.asarray(mesh.faces),np.asarray(mesh.visual.vertex_colors))
    return result,{'inference_seconds':time.perf_counter()-started,'meshing_attempts':attempts,
        'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved()}


def _publish(output_directory,arrays,mapping,metadata,cancel):
    import numpy as np
    root=Path(output_directory).resolve();root.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex;staging=root/('.'+token+'.part');final=root/token
    staging.mkdir(exist_ok=False)
    try:
        common._cancelled(cancel)
        with (staging/'mesh.npz').open('xb') as stream:
            np.savez_compressed(stream,**arrays);stream.flush();os.fsync(stream.fileno())
        data=(staging/'mesh.npz').read_bytes()
        manifest={'schema_version':1,'kind':'generate','width':mapping['input_size'][0],
            'height':mapping['input_size'][1], 'mesh':{'file':'mesh.npz','sha256':hashlib.sha256(data).hexdigest(),
            'size':len(data),'vertices':len(arrays['vertices']),'faces':len(arrays['faces'])},'metadata':metadata}
        with (staging/'manifest.json').open('x',encoding='utf8') as stream:
            json.dump(manifest,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
        common._cancelled(cancel);common._publish_staging(staging,final,cancel)
        return str(final/'manifest.json')
    except BaseException:
        common._cleanup_staging(staging);raise


def run_shape(input_path,output_directory,runtime_root,params=None,
              progress=lambda stage,detail:None,cancel=lambda:False,appearance_path=None):
    global LAST_PROVIDER,LAST_MODEL
    if not _RUN_LOCK.acquire(blocking=False):raise RuntimeError('本 worker 已有生成任务')
    try:
        if __package__:from . import gen_prepare as prepare
        else:import gen_prepare as prepare
        from PIL import Image,ImageOps
        import numpy as np
        started=time.perf_counter();requested_params=dict(params or {});params=parameters(params);common._cancelled(cancel)
        progress('verify_runtime',{});info=prepare.verify_runtime(runtime_root)
        source=Path(input_path).resolve(strict=True)
        if not source.is_file() or source.stat().st_size>256*1024*1024:raise ValueError('生成图片文件无效')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        progress('decode_image',{})
        with Image.open(source) as opened:
            if opened.width*opened.height>common.MAX_PIXELS:raise ValueError('生成图片尺寸超过预算')
            orientation=params['source_orientation']
            if orientation is None:
                orientation=int(opened.getexif().get(274,1));oriented=ImageOps.exif_transpose(opened)
            else:
                transforms={2:Image.Transpose.FLIP_LEFT_RIGHT,3:Image.Transpose.ROTATE_180,
                    4:Image.Transpose.FLIP_TOP_BOTTOM,5:Image.Transpose.TRANSPOSE,
                    6:Image.Transpose.ROTATE_270,7:Image.Transpose.TRANSVERSE,8:Image.Transpose.ROTATE_90}
                oriented=opened.transpose(transforms[orientation]) if orientation!=1 else opened.copy()
        image=oriented.convert('RGBA')
        appearance=image.copy()
        appearance_digest=None
        if appearance_path is not None:
            appearance_path=mesh_asset.no_links(appearance_path)
            appearance_digest=mesh_asset.sha256(appearance_path)
            with Image.open(appearance_path) as opened:
                if opened.width*opened.height>mesh_asset.MAX_PIXELS:raise ValueError('外观图片尺寸超过预算')
                appearance=ImageOps.exif_transpose(opened).convert('RGBA')
            if abs(appearance.width/appearance.height-image.width/image.height)>.02:
                raise ValueError('外观图片与生成裁切比例不匹配')
        pixels_digest=hashlib.sha256(np.asarray(image).tobytes()).hexdigest()
        alpha=np.asarray(image.getchannel('A'),dtype=np.float32)[::-1]/255.
        image,mapping=prepare_image(image,params['foreground_ratio'])
        model,reused=_model(info,params,progress,cancel)
        (vertices,faces,colors),timing=_predict(model,image,params,progress,cancel)
        progress('align_generate',{})
        alignment={};alignment_start=time.perf_counter()
        arrays,matrix=orient_and_align(vertices,faces,colors,mapping,alpha if params['align_pose'] else None,alignment)
        if not params['align_pose']:
            alignment.update(rotation_degrees=[0.,0.,0.],method='fixed-axis-uniform-scale')
        timing['alignment_seconds']=time.perf_counter()-alignment_start
        common._cancelled(cancel)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:raise RuntimeError('生成期间输入图片发生变化')
        metadata={'backend':'triposr','provider':PROVIDER,'model_id':info['model_id'],
            'model_revision':info['model_revision'],'model_sha256':info['model_sha256'],
            'input_sha256':digest,'input_size':mapping['input_size'],'versions':info['versions'],
            'source_orientation_applied':orientation,
            'params':params,'preprocessing':mapping,'projection':{'kind':'orthographic',
            'coordinates':'x-right,y-up,z-towards-viewer','units':'input-longest-side',
            'uv_origin':'bottom-left','native_to_object':matrix,'alignment':alignment['method'],'fit':alignment},
            'colors_space':'sRGB','front_domain':'FACE','timing':dict(timing,session_reused=reused,
            total_seconds=time.perf_counter()-started),'peak_rss_bytes':common.peak_rss_bytes()}
        metadata.update(input_file_sha256=digest, input_pixels_sha256=pixels_digest,
            code_revision=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            requested_params=requested_params, effective_params=params,
            appearance_input_sha256=appearance_digest)
        mesh = dict(vertices=arrays['vertices'], faces=arrays['faces'], colors=arrays['colors'],
                    material_indices=1-arrays['front'].astype(np.int32),
                    uv_sets={'UVMap': arrays['uv'][arrays['faces']]})
        output_directory=mesh_asset.no_links(output_directory);output_directory.mkdir(parents=True,exist_ok=True)
        owned_color=output_directory/('appearance-'+uuid.uuid4().hex+'.png')
        try:
            appearance.save(owned_color,format='PNG')
            if appearance_path is not None and mesh_asset.sha256(appearance_path)!=appearance_digest:
                raise ValueError('生成期间外观图片改变')
            manifest=str(mesh_asset.write_asset(output_directory/uuid.uuid4().hex,
                source=mesh, working=None, materials=[{'textures': {'base_color': dict(resource='color',
                    uv_set='UVMap', color_space='sRGB')}}, {'vertex_color': True}],
                resources={'color': owned_color}, provenance=metadata,
                coordinates=dict(handedness='right', axes='x-right,y-up,z-towards-viewer',
                    units='input-longest-side', transform_chain=[metadata['projection']]), cancel=cancel))
        finally:
            owned_color.unlink(missing_ok=True)
        LAST_PROVIDER,LAST_MODEL=PROVIDER,(info['model_id'],info['model_revision'])
        progress('completed',{'manifest':manifest,'faces':len(arrays['faces'])})
        return manifest
    finally:
        _RUN_LOCK.release()


def close_sessions(*args,**kwargs):
    # Called as the worker is shutting down. Process teardown owns CUDA cleanup;
    # do not unload native libraries or models during another job's lifetime.
    return None


def run_generate_stages(input_path, output_directory, runtime_root, params=None,
                        progress=lambda stage, detail: None, cancel=lambda: False, resume_job=None,
                        blender_executable=None, appearance_path=None, appearance_settings=None):
    if __package__:
        from . import generation_pipeline
    else:
        import generation_pipeline
    shape = run_shape
    if Path(input_path).suffix == '.json':
        if __package__:
            from . import multiview_inputs
        else:
            import multiview_inputs
        frozen = multiview_inputs.read(input_path)
        if set(frozen['views']) != {'front'}:
            raise ValueError('TripoSR 仅支持主图；多图请使用 Hunyuan')
        def shape(source, destination, root, **kwargs):
            data, images, views, resources = multiview_inputs.prepare_images(source, Path(destination)/'inputs',
                kwargs['progress'], kwargs['cancel'])
            result = Path(run_shape(resources['input_front'], Path(destination)/'predicted', root, **kwargs))
            info = mesh_asset.read_stage(result)
            provenance = dict(info['provenance'], input_sha256=mesh_asset.sha256(source),
                input_file_sha256=mesh_asset.sha256(source), input_digest=data['input_digest'],
                views=views, shape_views=['front'], draft_id=data['draft_id'], draft_revision=data['revision'])
            resources.update({key:result.parent/entry['file'] for key,entry in info['resources'].items()})
            return str(mesh_asset.write_asset(Path(destination)/'asset', source=info['source'], working=None,
                materials=info['materials'], resources=resources, provenance=provenance,
                coordinates=info['coordinates'], asset_id=info['asset_id'], parent_revision_id=info['revision_id']))
        appearance_settings = dict(resolution=frozen['settings'].get('texture_resolution',2048),
            enabled=frozen['settings'].get('texture',True), **(appearance_settings or {}))
    manifest = generation_pipeline.run(input_path, output_directory, runtime_root, params=params or {},
        shape=shape, progress=progress, cancel=cancel, resume_job=resume_job,
        blender_executable=blender_executable, appearance_path=appearance_path, appearance_settings=appearance_settings)
    info = mesh_asset.read_asset(manifest)['provenance']
    global LAST_PROVIDER, LAST_MODEL
    LAST_PROVIDER, LAST_MODEL = info['provider'], (info['model_id'], info['model_revision'])
    return manifest


def run_generate(input_path, output_directory, runtime_root, **kwargs):
    return run_generate_stages(input_path, output_directory, runtime_root, **kwargs)
