"""Local FLUX.2 Klein + Marigold, camera-locked views and existing UVs."""
import gc
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
try:
    from . import linked_runtime, mesh_asset, flux_views, flux_runtime
except ImportError:
    import linked_runtime, mesh_asset, flux_views, flux_runtime
PROMPT = ('Improve the clarity and material definition of this exact view of a 3D object. '
          'Recover fine surface texture and continue existing material patterns through blurred areas. '
          'Use detail appropriate to each visible material; keep polished surfaces smooth. '
          'Preserve the camera, silhouette, pose, proportions, expression, eyes, hands, base colors and seams exactly. '
          'Keep flat even lighting and the original background. Do not add lighting, reflections, objects, '
          'new features or a face on the back. Do not cover every material with the same noise.')

def load_pipeline(paths,stage):
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen2TokenizerFast
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers
    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
    if 'model' in paths:
        return load_diffusers(paths, stage)
    prompt=PROMPT
    config = Qwen3Config.from_pretrained(str(paths['config']/'text_encoder'), local_files_only=True)
    with init_empty_weights():
        text_encoder = Qwen3ForCausalLM(config)
    weights = load_file(str(paths['weights']/'text_encoder.safetensors'))
    if 'lm_head.weight' not in weights and config.tie_word_embeddings:
        weights['lm_head.weight'] = weights['model.embed_tokens.weight']
    text_encoder.load_state_dict(weights, strict=True, assign=True)
    del weights
    text_encoder.tie_weights()
    text_encoder.eval().requires_grad_(False).to('cuda')
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(paths['config']/'tokenizer'), local_files_only=True)
    stage('encode_prompt')
    with torch.inference_mode():
        prompt_embeds = Flux2KleinPipeline._get_qwen3_prompt_embeds(text_encoder=text_encoder,
            tokenizer=tokenizer, prompt=[prompt], device=torch.device('cuda'), max_sequence_length=512,
            hidden_states_layers=(9,18,27)).cpu()
    del text_encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    stage('transformer')
    with init_empty_weights():
        transformer = Flux2Transformer2DModel.from_config(json.loads((paths['config']/'transformer/config.json').read_text()))
    weights = load_file(str(paths['weights']/'transformer.safetensors'))
    weights = convert_flux2_transformer_checkpoint_to_diffusers(weights)
    transformer.load_state_dict(weights, strict=True, assign=True)
    del weights
    transformer.eval().requires_grad_(False)
    stage('vae')
    with init_empty_weights():
        vae = AutoencoderKLFlux2.from_config(json.loads((paths['config']/'vae/config.json').read_text()))
    vae.load_state_dict(load_file(str(paths['weights']/'vae.safetensors')), strict=True, assign=True)
    vae.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(paths['config']/'scheduler'), local_files_only=True)
    pipe = Flux2KleinPipeline(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=None,
                              transformer=transformer, is_distilled=True)
    pipe.enable_model_cpu_offload()
    return pipe, prompt_embeds


def load_diffusers(paths, stage):
    """Load the official folder layout, reusing already-downloaded weights."""
    import torch
    from transformers import Qwen3ForCausalLM, Qwen2TokenizerFast
    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
    root=paths['model'];local=dict(local_files_only=True,torch_dtype=torch.bfloat16)
    stage('text_encoder')
    encoder=Qwen3ForCausalLM.from_pretrained(str(root/'text_encoder'),**local).eval().to('cuda')
    tokenizer=Qwen2TokenizerFast.from_pretrained(str(root/'tokenizer'),local_files_only=True)
    stage('encode_prompt')
    with torch.inference_mode():
        embeds=Flux2KleinPipeline._get_qwen3_prompt_embeds(text_encoder=encoder,tokenizer=tokenizer,
            prompt=[PROMPT],device=torch.device('cuda'),max_sequence_length=512,hidden_states_layers=(9,18,27)).cpu()
    del encoder,tokenizer
    gc.collect();torch.cuda.empty_cache()
    stage('transformer')
    transformer=Flux2Transformer2DModel.from_pretrained(str(root/'transformer'),**local).eval()
    stage('vae')
    vae=AutoencoderKLFlux2.from_pretrained(str(root/'vae'),**local).eval()
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(str(root/'scheduler'),local_files_only=True)
    pipe=Flux2KleinPipeline(scheduler=scheduler,vae=vae,text_encoder=None,tokenizer=None,
        transformer=transformer,is_distilled=True)
    pipe.enable_model_cpu_offload()
    return pipe,embeds


def enhance(pipe, embeds, image, seed, quality):
    import torch
    def edit(im):
        return pipe(image=im,prompt_embeds=embeds.to('cuda'),width=im.width,height=im.height,
            num_inference_steps=4,guidance_scale=1.,generator=torch.Generator('cpu').manual_seed(seed)).images[0]
    if quality=='FAST': return edit(image)
    w,h=image.size;tile=1280
    out=np.zeros((h,w,3),np.float32);weight=np.zeros((h,w,1),np.float32)
    for y in (0,h-tile):
        for x in (0,w-tile):
            crop=image.crop((x,y,x+tile,y+tile))
            value=np.asarray(edit(crop.resize((1024,1024),Image.Resampling.LANCZOS)).resize((tile,tile),Image.Resampling.LANCZOS),np.float32)
            axis=np.minimum(np.arange(tile)+1,np.arange(tile,0,-1))/192
            feather=np.clip(axis,0,1);mask=(feather[:,None]*feather[None,:])[...,None]
            out[y:y+tile,x:x+tile]+=value*mask;weight[y:y+tile,x:x+tile]+=mask
    return Image.fromarray(np.uint8(np.clip(out/np.maximum(weight,1e-6),0,255)))


def main(request_path):
    import torch
    from diffusers import MarigoldIntrinsicsPipeline
    request=json.loads(Path(request_path).read_text(encoding='utf8'))
    source=Path(request['manifest']);out=Path(request['output']);out.mkdir(parents=True,exist_ok=True)
    settings=request['settings'];quality=settings.get('quality','FAST')
    if quality not in ('FAST','HIGH'):raise ValueError('FLUX 质量无效')
    resolution=int(settings.get('resolution',2048));seed=int(settings.get('seed',0))
    if resolution not in (1024,2048,4096) or not 0<=seed<2**31:raise ValueError('FLUX 参数无效')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    paths=flux_runtime.verify(settings['flux_root'],full=True)
    started=time.perf_counter();events=[]
    def stage(name):
        events.append(dict(stage=name,seconds=round(time.perf_counter()-started,3)))
        print('FLUX_STAGE '+name,flush=True)
    torch.set_num_threads(8);torch.cuda.reset_peak_memory_stats()
    info=mesh_asset.read_asset(source);views=[]
    size=768 if quality=='FAST' else 2048
    stage('render')
    for camera in flux_views.cameras(info['working']['vertices']):
        rgb,mask,depth=flux_views.render(info,source.parent,camera,size)
        if mask.sum()<64:continue
        path=out/(camera['name']+'-before.png');flux_views.save(path,rgb)
        views.append(dict(camera=camera,before=rgb,mask=mask,depth=depth,path=path))
    stage('load');pipe,embeds=load_pipeline(paths,stage)
    for i,view in enumerate(views):
        stage('edit '+str(i+1)+'/'+str(len(views)))
        image=Image.open(view['path']).convert('RGB')
        result=enhance(pipe,embeds,image,seed+i,quality)
        path=out/(view['camera']['name']+'-generated.png');result.save(path);view['generated']=path
    del pipe,embeds;gc.collect();torch.cuda.empty_cache()
    stage('delight')
    delight=MarigoldIntrinsicsPipeline.from_pretrained(str(paths['marigold']),variant='fp16',
        torch_dtype=torch.float16,local_files_only=True).to('cuda')
    details=[]
    for i,view in enumerate(views):
        stage('delight '+str(i+1)+'/'+str(len(views)))
        image=Image.open(view['generated']).convert('RGB')
        with torch.inference_mode():
            result=delight(image,num_inference_steps=4,ensemble_size=1,processing_resolution=768,
                           generator=torch.Generator('cuda').manual_seed(seed+i))
        # Official IID output is linear albedo, not display sRGB.
        linear=result.prediction[0]
        if linear.ndim!=3 or linear.shape[-1]!=3:raise ValueError('Marigold albedo 维度无效')
        srgb=flux_views.vp.srgb(np.clip(linear,0,1))
        if srgb.shape[:2]!=(size,size):
            srgb=np.asarray(Image.fromarray(np.uint8(srgb*255+.5)).resize((size,size),Image.Resampling.LANCZOS),np.float32)/255
        albedo=srgb[::-1].copy()
        # Intrinsic decomposition estimates broad illumination at 768px.
        # Carry the generated fine signal around that estimate so upscaling
        # the lighting prediction cannot erase the new material detail.
        generated=np.asarray(image,np.float32)[::-1]/255.
        albedo=flux_views.restore_fine_detail(generated,albedo,view['mask'])
        flux_views.save(out/(view['camera']['name']+'-albedo.png'),albedo)
        after,guard=flux_views.guarded_detail(view['before'],albedo,view['mask'])
        view['after']=after;details.append(dict(view=view['camera']['name'],**guard))
        flux_views.save(out/(view['camera']['name']+'-after.png'),after)
    del delight;gc.collect();torch.cuda.empty_cache()
    stage('bake')
    report=dict(engine='FLUX.2-klein-4B',delight='marigold-iid-lighting-v1-1',quality=quality,steps=4,
        seed=seed,views=len(views),view_resolution=size,prompt=PROMPT,guards=details,events=events,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    manifest=flux_views.publish(source,out/'asset',views,report,resolution)
    report.update(status='PASS',output_manifest=str(manifest),total_seconds=time.perf_counter()-started)
    (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('FLUX_DONE',flush=True)


if __name__=='__main__':main(sys.argv[1])
