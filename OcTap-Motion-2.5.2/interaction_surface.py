"""Whole closed-surface winding queries; isolated NVIDIA Warp dependency.

No Warp autodiff: return current closest triangle/barycentrics and recompute
distance in torch, preserving gradients for both characters.
"""
import numpy as np,torch
import warp as wp
from interaction_runtime import paths, warp_cache

# Keep the temporary cache alive for all Warp calls in this worker.
_CACHE, _CACHE_LIFETIME = warp_cache(paths()[0])
wp.config.kernel_cache_dir=str(_CACHE)
wp.init()

@wp.kernel
def query(meshes:wp.array(dtype=wp.uint64),points:wp.array2d(dtype=wp.vec3),faces:wp.array2d(dtype=int),bary:wp.array2d(dtype=wp.vec3),sign:wp.array2d(dtype=float)):
    i,j=wp.tid()
    result=wp.mesh_query_point_sign_winding_number(meshes[i^1],points[i,j],1000.0,2.0,.5)
    if result.result:
        faces[i,j]=result.face
        bary[i,j]=wp.vec3(result.u,result.v,1.0-result.u-result.v)
        sign[i,j]=result.sign
    else:
        faces[i,j]=-1
        sign[i,j]=1.0

class WindingSurface:
    def __init__(self,faces):
        self.faces=faces.long();self.indices=wp.from_torch(faces.flatten().int().contiguous())
        self.groups={}

    def distance(self,vertices,points=None):
        n,people,count,_=vertices.shape
        assert people==2
        flat=vertices.reshape(n*2,count,3)
        samples=flat if points is None else points.reshape(n*2,-1,3)
        stream=wp.stream_from_torch(torch.cuda.current_stream())
        with torch.no_grad(),wp.ScopedStream(stream):
            if n not in self.groups:
                meshes=[wp.Mesh(points=wp.from_torch(v.detach().clone(),dtype=wp.vec3),indices=self.indices,support_winding_number=True) for v in flat]
                ids=wp.array([m.id for m in meshes],dtype=wp.uint64,device='cuda')
                self.groups[n]=(meshes,ids)
            meshes,ids=self.groups[n]
            for mesh,v in zip(meshes,flat):
                wp.copy(mesh.points,wp.from_torch(v.detach().contiguous(),dtype=wp.vec3));mesh.refit()
            qface=torch.empty(samples.shape[:2],device=flat.device,dtype=torch.int32)
            bary=torch.empty_like(samples);sign=torch.empty(samples.shape[:2],device=flat.device)
            wp.launch(query,dim=samples.shape[:2],inputs=[ids,wp.from_torch(samples.detach().contiguous(),dtype=wp.vec3),wp.from_torch(qface),wp.from_torch(bary,dtype=wp.vec3),wp.from_torch(sign)],stream=stream)
        if (qface<0).any():raise RuntimeError('Closed mesh query failed')
        vertex_ids=self.faces[qface.long()]
        other=(torch.arange(n*2,device=flat.device)^1)[:,None,None]
        closest=(flat[other,vertex_ids]*bary[...,None]).sum(-2)
        distance=(samples-closest).square().sum(-1).clamp_min(1e-12).sqrt()
        return (distance*sign).reshape(n,2,-1),distance.reshape(n,2,-1)

