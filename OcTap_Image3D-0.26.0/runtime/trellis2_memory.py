"""Memory-bounded inference for the pinned TRELLIS.2 sparse decoder.

Voxel partitions include convolution halos; pointwise work is chunked without
changing the input lattice, model weights, subdivision masks or resolution.
"""
import types
import torch
import flex_gemm
from flex_gemm.ops.spconv import sparse_submanifold_conv3d
from trellis2.modules.sparse.conv import config as conv_config

def pointwise(function, value, chunk=131072):
    if len(value)<=chunk:return function(value)
    result=None
    for start in range(0,len(value),chunk):
        part=function(value[start:start+chunk])
        if result is None:result=part.new_empty((len(value),*part.shape[1:]))
        result[start:start+chunk]=part
    return result

def tiled_conv(module, value, limit=650000):
    if len(value.feats)<=limit:return module._ordinary(value)
    # Partition output coordinates; include a kernel-wide halo in every input tile.
    # Halos supply neighbors only: each output voxel is written exactly once.
    coords=value.coords
    xyz=coords[:,1:]
    extent=(xyz.max(0).values-xyz.min(0).values).cpu().numpy()
    axis=int(extent.argmax())+1
    position=coords[:,axis]
    low=int(position.min()); high=int(position.max())+1
    counts=torch.bincount(position-low,minlength=high-low).cpu().numpy()
    edges=[low]; occupied=0
    for i,count in enumerate(counts):
        occupied+=int(count)
        if occupied>=limit:edges.append(low+i+1);occupied=0
    if edges[-1]!=high:edges.append(high)
    radius=(module.kernel_size[axis-1]//2)*module.dilation[axis-1]
    result=value.feats.new_empty((len(coords),module.out_channels))
    flex_gemm.ops.spconv.set_algorithm(conv_config.FLEX_GEMM_ALGO)
    flex_gemm.ops.spconv.set_hashmap_ratio(conv_config.FLEX_GEMM_HASHMAP_RATIO)
    for lo,hi in zip(edges,edges[1:]):
        indices=torch.where((position>=lo-radius)&(position<hi+radius))[0]
        inner=(position[indices]>=lo)&(position[indices]<hi)
        output,neighbors=sparse_submanifold_conv3d(value.feats[indices].contiguous(),coords[indices].contiguous(),
            torch.Size([*value.shape,*value.spatial_shape]),module.weight,module.bias,None,module.dilation)
        result[indices[inner]]=output[inner]
        del output, neighbors, indices, inner
        torch.cuda.empty_cache()
    return value.replace(result)

def next_forward(self,x):
    h=self.conv(x)
    result=pointwise(lambda features:self.mlp(self.norm(features)),h.feats)
    result.add_(x.feats)
    return h.replace(result)

def up_forward(self,x,subdiv=None):
    if self.pred_subdiv:subdiv=self.to_subdiv(x)
    h=x.replace(pointwise(lambda features:torch.nn.functional.silu(self.norm1(features)),x.feats))
    h=self.conv1(h)
    mask=subdiv.replace(subdiv.feats>0) if subdiv is not None else None
    h=self.updown(h,mask)
    x=self.updown(x,mask)
    h=h.replace(pointwise(lambda features:torch.nn.functional.silu(self.norm2(features)),h.feats))
    h=self.conv2(h)
    repeat=self.out_channels//x.feats.shape[1]
    for start in range(0,len(h.feats),131072):
        h.feats[start:start+131072].add_(x.feats[start:start+131072].repeat_interleave(repeat,dim=1))
    return (h,subdiv) if self.pred_subdiv else h

def configure(model):
    if getattr(model, '_isb_bounded', False):return model
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    SparseUnetVaeDecoder.forward=decoder_forward
    model._isb_bounded=True
    for module in model.modules():
        name=type(module).__name__
        if name=='SparseConv3d':
            module._ordinary=module.forward
            module.forward=types.MethodType(tiled_conv,module)
        elif name in ('Linear','LayerNorm32'):
            original=module.forward
            module.forward=lambda value, fn=original:pointwise(fn,value)
        elif name=='SparseConvNeXtBlock3d':module._forward=types.MethodType(next_forward,module)
        elif name=='SparseResBlockC2S3d':module._forward=types.MethodType(up_forward,module)
    return model

def decoder_forward(self,x,return_subs=False,guide_subs=None):
    if self.training:raise ValueError('Inference only')
    if guide_subs is not None and self.pred_subdiv:raise ValueError('Unexpected guide')
    if return_subs and not self.pred_subdiv:raise ValueError('Decoder does not predict subdivisions')
    h=self.from_latent(x).type(self.dtype)
    subdivisions=[]
    for i,group in enumerate(self.blocks):
        for j,block in enumerate(group):
            if i<len(self.blocks)-1 and j==len(group)-1:
                if self.pred_subdiv:
                    h,subdivision=block(h);subdivisions.append(subdivision)
                else:h=block(h,subdiv=guide_subs[i] if guide_subs is not None else None)
            else:h=block(h)
    def finish(features):
        features=torch.nn.functional.layer_norm(features.to(x.dtype),features.shape[-1:])
        return torch.nn.functional.linear(features,self.output_layer.weight,self.output_layer.bias)
    h=h.replace(pointwise(finish,h.feats))
    return (h,subdivisions) if return_subs else h

