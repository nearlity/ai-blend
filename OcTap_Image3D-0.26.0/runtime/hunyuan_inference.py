"""Pinned Hunyuan shape generation with explicit input-view selection."""
import gc
import hashlib
import sys
import threading
import time
import uuid
from pathlib import Path

try:
    from . import hunyuan_prepare, multiview_inputs, mesh_asset, generation_pipeline
except ImportError:
    import hunyuan_prepare, multiview_inputs, mesh_asset, generation_pipeline

PROVIDER='PyTorchCUDA'
LAST_PROVIDER=None
LAST_MODEL=None
_LOCK=threading.Lock()


def parameters(values=None):
    defaults=dict(quality='FAST',max_faces=100000,accelerator='auto',intra_op_threads=8,seed=12345,source_orientation=1,view_policy='ALL',model_variant='MULTI20')
    if not isinstance(values or {},dict) or set(values or {})-set(defaults):raise ValueError('未知多图参数')
    result=dict(defaults,**(values or {}))
    if result['model_variant'] not in ('SINGLE21','MULTI20'):raise ValueError('未知 Hunyuan 模型版本')
    if result['quality'] not in multiview_inputs.QUALITY:raise ValueError('未知质量档')
    if result['view_policy'] not in ('ALL','FRONT'):raise ValueError('未知建模输入方式')
    for key,low,high in [('max_faces',1000,mesh_asset.WORK_FACES),('intra_op_threads',1,32),('seed',0,2**31-1)]:
        if type(result[key]) is not int or not low<=result[key]<=high:raise ValueError('多图参数超出范围：'+key)
    if result['accelerator']!='auto':raise ValueError('Hunyuan 需要 NVIDIA CUDA')
    return result


def preload_dependencies():
    import torch
    import diffusers
    import transformers
    # Initialize native SciPy extensions on the worker's main thread before
    # the control reader and inference threads exist (Windows DLL loading).
    import scipy.sparse.linalg
    import scipy.spatial
    import trimesh
    import pymeshlab


def run_shape(input_path, output_directory, runtime_root, params=None, progress=lambda *_:None,
              cancel=lambda:False, appearance_path=None):
    import numpy as np
    import torch
    global LAST_PROVIDER,LAST_MODEL
    if not _LOCK.acquire(blocking=False):raise RuntimeError('多图模型正在运行')
    pipeline=None
    try:
        params=parameters(params)
        def check():
            if cancel():raise InterruptedError('生成已取消')
        check();started=time.perf_counter()
        progress('verify_runtime',{})
        info=hunyuan_prepare.verify_runtime(runtime_root)
        for path in reversed(info['source_paths']):
            if path not in sys.path:sys.path.insert(0,path)
        output=mesh_asset.no_links(output_directory);output.mkdir(parents=True,exist_ok=True)
        data,images,views,resources=multiview_inputs.prepare_images(input_path,output/'inputs',progress, cancel)
        available_views=list(multiview_inputs.ordered_views(images))
        images=multiview_inputs.selected_shape_views(images,params['view_policy'])
        views={name:views[name] for name in images}
        used_resources={value for view in views.values() for key,value in view.items() if key in ('resource','original_resource')}
        resources={key:path for key,path in resources.items() if key in used_resources}
        input_digest=mesh_asset.sha256(input_path)
        if not torch.cuda.is_available():raise RuntimeError('没有可用的 NVIDIA CUDA')
        torch.set_num_threads(params['intra_op_threads'])
        torch.cuda.reset_peak_memory_stats();progress('load_model',{})
        try:
            from . import hunyuan21_shape
        except ImportError:
            import hunyuan21_shape
        single21 = params['model_variant']=='SINGLE21'
        if single21 and len(images)!=1:raise ValueError('Hunyuan 2.1 单图模型只接受主图')
        if single21:
            pipeline, single_config = hunyuan21_shape.load(runtime_root)
            info.update(model_id='tencent/Hunyuan3D-2.1', model_revision=single_config.get('revision','local'),
                        model_sha256=single_config.get('sha256',''),
                        source_revision='82920d643c0dc2f7bfd7255f45f62d386edfe60c')
        else:
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
            default=torch.get_default_dtype();torch.set_default_dtype(torch.float16)
            try:
                pipeline=Hunyuan3DDiTFlowMatchingPipeline.from_single_file(info['model_path'],info['config_path'],
                    use_safetensors=True,device='cuda',dtype=torch.float16)
            finally:torch.set_default_dtype(default)
        check();load_seconds=time.perf_counter()-started
        processor=pipeline.image_processor;received=[]
        margins=multiview_inputs.foreground_margins(images)
        class CheckedProcessor:
            def __call__(self,image_dict,**kwargs):
                batches=[]
                for view,image in multiview_inputs.ordered_views(image_dict).items():
                    batches.append(processor({view:image},border_ratio=margins[view]))
                result=dict(image=torch.cat([b['image'] for b in batches],dim=1),
                    mask=torch.cat([b['mask'] for b in batches],dim=1),
                    view_idxs=[b['view_idxs'][0] for b in batches])
                expected=[multiview_inputs.VIEW_INDEX[v] for v in multiview_inputs.ordered_views(images)]
                actual=list(result.get('view_idxs',()))
                if actual!=expected or result['image'].shape[1]!=len(expected):raise ValueError('模型视图清单不匹配')
                received.append(dict(view_indices=actual,tensor_shape=list(result['image'].shape)))
                return result
        if not single21:
            pipeline.image_processor=CheckedProcessor()
        steps,resolution=(hunyuan21_shape.QUALITY if single21 else multiview_inputs.QUALITY)[params['quality']]
        def callback(index,timestep,values):
            check()
            progress('infer_generate',dict(completed=index+1,total=steps,provider=PROVIDER))
            if index+1==steps:progress('extract_mesh',dict(resolution=resolution))
        infer_started=time.perf_counter()
        mesh=pipeline(image=images['front'] if single21 else images,num_inference_steps=steps,octree_resolution=resolution,num_chunks=20000,
            generator=torch.Generator(device='cuda').manual_seed(params['seed']),output_type='trimesh',mc_algo='mc',
            callback=callback,callback_steps=1)[0]
        torch.cuda.synchronize();check()
        if single21:
            received.append(dict(views=['front'],processor='ImageProcessorV2',border_ratio=.15))
            from hy3dshape.postprocessors import FloaterRemover, DegenerateFaceRemover
            mesh=DegenerateFaceRemover()(FloaterRemover()(mesh))
        if not received:raise ValueError('模型没有记录实际视图')
        timing=dict(load_seconds=load_seconds,inference_seconds=time.perf_counter()-infer_started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        try:
            from . import source_budget
        except ImportError:
            import source_budget
        vertices,faces,budget=source_budget.constrain(mesh.vertices,mesh.faces,cancel=cancel,progress=progress)
        if not np.isfinite(vertices).all() or len(vertices)<4 or not len(faces):raise ValueError('生成网格无效')
        tri=vertices[faces];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        keep=np.einsum('ij,ij->i',normal,normal)>0
        faces=faces[keep]
        used,indices=np.unique(faces,return_inverse=True);vertices=vertices[used];faces=indices.reshape(-1,3).astype('<i4')
        center=(vertices.min(0)+vertices.max(0))*.5;scale=1/max(float(np.ptp(vertices,axis=0).max()),1e-8)
        points=(vertices-center)*scale
        transform=np.eye(4);transform[:3,:3]*=scale;transform[:3,3]=-center*scale
        uv=np.clip(points[:,:2]+.5,0,1).astype('<f4')
        surface=dict(vertices=points.astype('<f4'),faces=faces,material_indices=np.zeros(len(faces),np.int32),
            uv_sets={'UVMap':uv[faces]})
        effective=dict(params,steps=steps,octree_resolution=resolution)
        provenance=dict(backend='hunyuan',provider=PROVIDER,model_id=info['model_id'],model_revision=info['model_revision'],
            model_sha256=info['model_sha256'],code_revision=info['source_revision'],versions=info['versions'],
            requested_params=params,effective_params=effective,input_file_sha256=input_digest,input_sha256=input_digest,
            input_size=list(images['front'].size),
            views=views,shape_views=list(multiview_inputs.ordered_views(images)),model_received_views=received,
            input_available_views=available_views,view_policy=params['view_policy'],
            input_digest=data['input_digest'],draft_id=data['draft_id'],draft_revision=data['revision'],
            preprocessing=dict(kind='upstream_single_v21' if single21 else 'upstream_mv_v2_shared_height',view_order=multiview_inputs.VIEWS,
                               foreground_ratio=.85,view_margins=margins),
            timing=timing,source_budget=budget,removed_degenerate_faces=int((~keep).sum()),native_to_object=transform.tolist())
        check()
        if mesh_asset.sha256(input_path)!=input_digest:raise ValueError('生成期间输入改变')
        manifest=mesh_asset.write_asset(output/uuid.uuid4().hex,source=surface,working=None,
            materials=[dict(base_color=[.5,.5,.5,1],roughness=.5)],resources=resources,provenance=provenance,
            coordinates=dict(handedness='right',axes='x-right,y-up,z-towards-viewer',units='normalized-object',
                transform_chain=[dict(native_to_object=transform.tolist(),kind='fixed-axis-uniform-scale')]),cancel=cancel)
        LAST_PROVIDER,LAST_MODEL=PROVIDER,(info['model_id'],info['model_revision'])
        return str(manifest)
    finally:
        # CPU UV/appearance stages must not retain this model's CUDA allocation.
        pipeline=None
        gc.collect()
        if torch.cuda.is_initialized():torch.cuda.empty_cache()
        _LOCK.release()


def run_generate_stages(input_path,output_directory,runtime_root,params=None,progress=lambda *_:None,
        cancel=lambda:False,resume_job=None,blender_executable=None,appearance_path=None,appearance_settings=None):
    settings=multiview_inputs.read(input_path)['settings']
    appearance=dict(resolution=settings.get('texture_resolution',2048),channels=['base_color','normal'],
                    enabled=settings.get('texture',True),multiview=True)
    appearance.update(appearance_settings or {})
    manifest=generation_pipeline.run(input_path,output_directory,runtime_root,params=parameters(params),shape=run_shape,
        progress=progress,cancel=cancel,resume_job=resume_job,blender_executable=blender_executable,
        appearance_settings=appearance,source_program=Path(__file__))
    info=mesh_asset.read_asset(manifest)['provenance']
    global LAST_PROVIDER,LAST_MODEL
    LAST_PROVIDER,LAST_MODEL=info['provider'],(info['model_id'],info['model_revision'])
    return manifest


def run_generate(*args,**kwargs):return run_generate_stages(*args,**kwargs)


def close_sessions(*args,**kwargs):return None
