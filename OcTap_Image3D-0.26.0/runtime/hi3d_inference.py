"""Hi3D 1.0 detail refinement of an existing OcTap asset, in the Hi3D Python.

Input: the asset's high-resolution source surface and its front photo. Output:
a source-only revision (same asset id, parent = input revision) carrying the
view resources, ready for a new working mesh / UV / bake. The upstream
pipeline, weights and sampler are unchanged; models are made resident one
stage at a time ("staged") so 1024/1536 fit a 12 GB card.
"""
import argparse
from dataclasses import asdict, is_dataclass
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mesh_asset  # noqa: E402
import hi3d_inputs  # noqa: E402

MODEL_REVISION = 'd502e938cbedc6e87aba8884614c5ca6d177a4b6'


def _stable_decoder_attention():
    """Use PyTorch SDPA for the decoder's padded local attention windows.

    The flash-attn extension is not numerically reliable on every supported
    Windows GPU. Keep the trained ordering/scale and half-precision fused
    SDPA. Forcing float32 here selects the much slower math backend.
    """
    import torch
    from torch.nn import functional as F
    from sparc3d.models.autoencoders import blocks

    class WindowAttention:
        @staticmethod
        def flash_attn_varlen_qkvpacked_func(qkv, offsets, max_seqlen, dropout_p=0, softmax_scale=None, **unused):
            lengths=offsets[1:]-offsets[:-1]
            if not bool(torch.all(lengths==max_seqlen)):
                raise ValueError('Hi3D decoder has unexpected unpadded attention windows')
            count=len(lengths);heads=qkv.shape[2];channels=qkv.shape[3]
            windows=qkv.reshape(count,max_seqlen,3,heads,channels)
            result=torch.empty((count,max_seqlen,heads,channels),device=qkv.device,dtype=qkv.dtype)
            for begin in range(0,count,128):
                q,k,v=windows[begin:begin+128].permute(2,0,3,1,4).unbind(0)
                value=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,scale=softmax_scale)
                if not torch.isfinite(value).all():raise ValueError('Hi3D decoder returned non-finite attention')
                result[begin:begin+128]=value.transpose(1,2).to(qkv.dtype)
            return result.reshape(-1,heads,channels)

    original=blocks.SerializedAttention.__init__
    def initialize(self,*args,**kwargs):
        original(self,*args,**kwargs)
        self._flash_attn=WindowAttention
    blocks.SerializedAttention.__init__=initialize


def _meta_transformer(root, artifact_name):
    """Strict checkpoint load without allocating throwaway random parameters."""
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from sparc3d.models.transformers import Sparc3DTransformer, Sparc3DTransformerConfig
    if artifact_name not in {'transformer_512', 'transformer_1024'}:
        raise ValueError('Unsupported transformer artifact')
    artifact = Path(root)/artifact_name
    config = Sparc3DTransformerConfig.from_dict(json.loads((artifact/'config.json').read_text()))
    with init_empty_weights(include_buffers=False):
        model = Sparc3DTransformer(config)
    expected = model.state_dict()
    weights = load_file(str(artifact/'model.safetensors'), device='cpu')
    weights = {k: v.to(dtype=expected[k].dtype) if k in expected else v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True, assign=True)
    if any(t.is_meta for t in list(model.parameters())+list(model.buffers())):
        raise ValueError('Unmaterialized Hi3D tensor after strict loading')
    return model.to('cpu').eval()


def _icp(vertices, target, torch, samples=40000, iterations=40, trim=.8):
    """Trimmed similarity ICP (Umeyama) of the Hi3D surface onto the input surface.

    Only the closest 80% of correspondences vote, so parts Hi3D adds or drops do
    not drag the fit. The result is kept only if it clearly lowers the distance
    and stays a small, plausible correction of the bbox placement.
    """
    import numpy as np
    rng = np.random.default_rng(0)
    pick = lambda array: array[rng.choice(len(array), min(samples, len(array)), replace=False)]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    moving = torch.as_tensor(pick(vertices), device=device, dtype=torch.float64)
    fixed = torch.as_tensor(pick(target), device=device, dtype=torch.float64)
    diagonal = max(float(np.linalg.norm(np.ptp(target, axis=0))), 1e-8)

    def nearest(points):
        values, indices = [], []
        for chunk in points.split(2048):
            distance, index = torch.cdist(chunk, fixed).min(1)
            values.append(distance); indices.append(index)
        return torch.cat(values), torch.cat(indices)

    scale, rotation = 1., torch.eye(3, device=device, dtype=torch.float64)
    shift = torch.zeros(3, device=device, dtype=torch.float64)
    before, _ = nearest(moving)
    previous = float('inf')
    for _ in range(iterations):
        distance, index = nearest(scale*moving@rotation.T+shift)
        keep = distance <= torch.quantile(distance, trim)
        a, b = moving[keep], fixed[index[keep]]
        ma, mb = a.mean(0), b.mean(0); a0, b0 = a-ma, b-mb
        u, singular, vt = torch.linalg.svd(b0.T@a0/len(a))
        d = torch.ones(3, device=device, dtype=torch.float64)
        d[2] = torch.sign(torch.linalg.det(u@vt))
        rotation = u@torch.diag(d)@vt
        scale = float((singular*d).sum()/((a0**2).sum()/len(a)))
        shift = mb-scale*rotation@ma
        current = float(distance[keep].mean())
        if previous-current < 1e-7*diagonal:
            break
        previous = current
    after, _ = nearest(scale*moving@rotation.T+shift)
    angle = float(torch.rad2deg(torch.arccos(torch.clamp((torch.trace(rotation)-1)/2, -1, 1))))
    median_before, median_after = float(before.median())/diagonal, float(after.median())/diagonal
    applied = median_after < median_before*.98 and angle < 15 and abs(scale-1) < .15
    report = dict(applied=bool(applied), icp_scale=scale, icp_rotation_degrees=angle,
                  icp_shift_relative=float(shift.norm())/diagonal,
                  median_distance_before=median_before, median_distance_after=median_after,
                  p90_distance_before=float(torch.quantile(before, .9))/diagonal,
                  p90_distance_after=float(torch.quantile(after, .9))/diagonal, units='fraction of input diagonal')
    if not applied:
        return vertices, report
    full = torch.as_tensor(vertices, device=device, dtype=torch.float64)
    moved = (scale*full@rotation.T+shift).cpu().numpy().astype('<f4')
    return moved, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resolution', type=int, choices=(512, 1024, 1536), default=1024)
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--target-faces', type=int, default=1000000)
    args = parser.parse_args()
    if not 10 <= args.steps <= 50 or not 100000 <= args.target_faces <= mesh_asset.SOURCE_FACES:
        raise ValueError('Hi3D parameters outside the validated range')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', SPCONV_ALGO='native',
                      TRITON_CACHE_DIR=str(args.runtime/'triton-cache'))
    started = time.monotonic()
    report = dict(status='RUNNING', engine='Hi3D 1.0', model_revision=MODEL_REVISION, resolution=args.resolution,
                  steps=args.steps, seed=args.seed, target_faces=args.target_faces, manifest=str(args.manifest))
    save = lambda: (output/'result.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding='utf8')
    save()
    before = mesh_asset.sha256(args.manifest)
    try:
        import numpy as np
        import torch
        import trimesh
        from PIL import Image
        from sparc3d import Sparc3DPipeline
        from sparc3d.pipelines import loader
        _stable_decoder_attention()
        report['decoder_attention']='torch-sdpa-fp16'
        torch.set_num_threads(8)
        info = mesh_asset.read_asset(args.manifest)
        source, image_path, input_report = hi3d_inputs.select(info, args.manifest)
        image, image_report = hi3d_inputs.image_for_pipeline(info, args.manifest, args.runtime)
        input_report.update(image_report)
        report.update(input_faces=int(len(source['faces'])), reference=str(image_path), input_selection=input_report)
        image.save(output/'conditioning-input.png')
        save()
        loader.load_transformer = _meta_transformer
        print('HI3D_STAGE load', flush=True)

        def progress(event):
            detail = asdict(event) if is_dataclass(event) else dict(value=str(event))
            print('HI3D_PROGRESS '+json.dumps(detail, default=str), flush=True)
        pipeline = Sparc3DPipeline.from_pretrained(str(args.runtime/'models/hi3d'), local_files_only=True,
                                                   dino_model_id=str(args.runtime/'models/dinov2'),
                                                   clip_model_id=str(args.runtime/'models/clip'), progress_callback=progress)
        pipeline._device = torch.device('cuda')
        conditioner = pipeline.conditioner

        class StagedConditioner:
            def __call__(self, *values, **options):
                conditioner.to('cuda')
                try:
                    return conditioner(*values, **options)
                finally:
                    conditioner.to('cpu'); torch.cuda.empty_cache()
        pipeline.conditioner = StagedConditioner()
        sample = pipeline._sample_latents

        def staged_sample(transformer, *values, **options):
            if options.get('pass_index', 0)>0:
                values=list(values)
                values[3]=min(args.steps,15)
            transformer.to('cuda')
            try:
                return sample(transformer, *values, **options)
            finally:
                transformer.to('cpu'); torch.cuda.empty_cache()
        pipeline._sample_latents = staged_sample
        decode = pipeline._decode_latents

        def staged_decode(*values, **options):
            pipeline.vae.to('cuda')
            try:
                return decode(*values, **options)
            finally:
                pipeline.vae.to('cpu'); torch.cuda.empty_cache()
        pipeline._decode_latents = staged_decode
        postprocess = pipeline._postprocess_mesh
        pipeline._postprocess_mesh = lambda mesh, *, target_face_count: postprocess(mesh, target_face_count=args.target_faces)
        report['load_seconds'] = time.monotonic()-started; save()
        coarse = trimesh.Trimesh(vertices=source['vertices'], faces=source['faces'], process=False)
        torch.cuda.reset_peak_memory_stats()
        print('HI3D_STAGE infer', flush=True)
        tick = time.monotonic()
        result = pipeline(image, coarse, resolution=args.resolution, num_inference_steps=args.steps,
                          seed=args.seed)
        torch.cuda.synchronize()
        report['inference_seconds'] = time.monotonic()-tick
        print('HI3D_STAGE align', flush=True)
        refined = result.mesh
        # Hi3D returns a normalized surface. Restore the input's bbox center and
        # largest extent (uniform), keeping the OcTap x-right/y-up/z-front frame.
        center_in, center_out = coarse.bounds.mean(axis=0), refined.bounds.mean(axis=0)
        scale = float(coarse.extents.max()/refined.extents.max())
        vertices = ((np.asarray(refined.vertices)-center_out)*scale+center_in).astype('<f4')
        # Removed fragments or an added part move the bbox; a trimmed similarity
        # ICP against the input surface recovers the true placement when it helps.
        vertices, alignment = _icp(vertices, np.asarray(source['vertices'], np.float32), torch)
        alignment.update(kind='bbox_uniform+trimmed_similarity_icp' if alignment['applied'] else 'bbox_uniform',
                         bbox_scale=scale)
        faces = np.asarray(refined.faces, dtype='<i4')
        if len(vertices) > mesh_asset.SOURCE_VERTICES or len(faces) > mesh_asset.SOURCE_FACES:
            raise ValueError('Hi3D result exceeds the source mesh budget')
        surface = dict(vertices=vertices, faces=faces, material_indices=np.zeros(len(faces), np.int32),
                       uv_sets={'UVMap': np.clip(vertices[:, :2]+.5, 0, 1)[faces].astype('<f4')})
        views = {v: e for v, e in info['provenance'].get('views', {}).items()}
        keep = {value for view in views.values() for key, value in view.items() if key in ('resource', 'original_resource')}
        resources = {k: args.manifest.parent/v['file'] for k, v in info['resources'].items() if k in keep}
        provenance = {k: v for k, v in info['provenance'].items() if k not in ('bake_report', 'work_mesh', 'structure',
                                                                                  'paint_report', 'paint_front_binding')}
        provenance['refinement'] = dict(engine='Hi3D 1.0', model_revision=MODEL_REVISION, resolution=args.resolution,
                                        achieved_resolution=getattr(result, 'resolution', None), steps=args.steps, seed=args.seed,
                                        subsequent_steps=min(args.steps,15), **input_report,
                                        target_faces=args.target_faces, input_faces=int(len(source['faces'])),
                                        output_faces=int(len(faces)), alignment=alignment,
                                        parent_revision_id=info['revision_id'],
                                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
        manifest = mesh_asset.write_asset(output/'asset', source=surface, working=None,
                                          materials=[dict(base_color=[.7, .7, .7, 1.], roughness=.5)], resources=resources,
                                          provenance=provenance, asset_id=info['asset_id'],
                                          parent_revision_id=info['revision_id'], coordinates=info['coordinates'])
        report.update(status='PASS', output_manifest=str(manifest), output_faces=int(len(faces)),
                      seconds_total=time.monotonic()-started, refinement=provenance['refinement'])
    except Exception:
        report.update(status='FAILED', traceback=traceback.format_exc())
        raise
    finally:
        report['source_unchanged'] = mesh_asset.sha256(args.manifest) == before
        save()
    print(report['status'], output, flush=True)


if __name__ == '__main__':
    main()
