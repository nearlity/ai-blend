"""Bounded visible-arm reprojection on an immutable stabilized trajectory.

Only upper arms and elbows are optimized. Root, legs, torso and head remain
exactly unchanged; wrist compensation retains each original palm orientation.
"""
import numpy as np
from interaction_feet import fk, PARENTS


def refine(rotations, translation, rest, image_joints, focal, center, observations, fps,
           check=lambda:None, steps=280):
    import torch
    n=len(rotations)
    if (np.shape(rotations)!=(n,2,24,3,3) or np.shape(translation)!=(n,2,3)
            or np.shape(rest)!=(2,24,3) or np.shape(image_joints)!=(n,2,26,3)
            or np.shape(observations['xy'])!=(n,2,17,2) or np.shape(observations['weight'])!=(n,2,17)):
        raise ValueError('Invalid image-guided pair trajectory')
    values=[rotations,translation,rest,image_joints,focal,center,observations['xy'],observations['weight']]
    if fps<=0 or not np.isfinite(fps) or not all(np.isfinite(v).all() for v in values):
        raise ValueError('Non-finite image evidence')
    base=np.asarray(rotations,dtype=np.float32)
    weights=np.asarray(observations['weight'][:,:,5:11],dtype=np.float32).copy()
    if n<8 or np.count_nonzero(weights[:,:,2:])<8:
        return base.copy(),dict(applied=False,reason='insufficient visible arms')
    ids=[16,17,18,19,20,21]
    joints,world=fk(base,rest,translation)
    offsets=image_joints[:,:,5:11]+translation[:,:,None]-joints[:,:,ids]
    localoff=np.einsum('tpjki,tpjk->tpji',world[:,:,ids],offsets)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32)
    rot=tensor(base);trans=tensor(translation);reference=tensor(rest);off=tensor(localoff)
    xy=tensor(observations['xy'][:,:,5:11]);weight=tensor(weights)
    focal=tensor(focal)[:,:,None,None];center=tensor(center)[:,:,None]
    parameter=torch.nn.Parameter(torch.zeros(n,2,4,3))
    optimizer=torch.optim.Adam([parameter],lr=.025)
    limits=tensor([40,40,55,55])[None,None,:,None]*np.pi/180
    def solve():
        rv=torch.tanh(parameter)*limits
        rv=rv*torch.clamp(limits/rv.norm(dim=-1,keepdim=True).clamp_min(1e-8),max=1)
        x,y,z=rv.unbind(-1);zero=x*0
        skew=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],-1).reshape(n,2,4,3,3)
        delta=torch.linalg.matrix_exp(skew)
        local=[rot[:,:,k] for k in range(24)]
        for i,k in enumerate(ids[:4]):local[k]=delta[:,:,i]@local[k]
        positions=[];global_rot=[]
        for k,parent in enumerate(PARENTS):
            if parent<0:
                positions.append(reference[None,:,k]+trans);global_rot.append(local[k])
            else:
                positions.append(positions[parent]+(global_rot[parent]@(reference[None,:,k]-reference[None,:,parent])[...,None])[...,0])
                global_rot.append(global_rot[parent]@local[k])
        point=torch.stack([positions[k] for k in ids],2)+(torch.stack([global_rot[k] for k in ids],2)@off[...,None])[...,0]
        screen=point[...,:2]/point[...,2:].clamp_min(.1)*focal+center
        return rv,screen,torch.stack(local,2),torch.stack(global_rot,2)
    def error(screen):
        pixel=(screen-xy)/12
        return ((torch.sqrt(1+pixel.square().sum(-1))-1)*weight).sum()/weight.sum().clamp_min(1)
    before=float(error(solve()[1]).detach())
    for step in range(steps):
        if step%10==0:check()
        optimizer.zero_grad();rv,screen,local,global_rot=solve()
        image=error(screen)
        prior=.10*(rv/.35).square().mean()
        temporal=2*(torch.diff(rv,n=2,dim=0)/.025*(fps/24)**2).square().mean()
        temporal+=.02*(torch.diff(rv,dim=0)/.05*(fps/24)).square().mean()
        loss=image+prior+temporal
        loss.backward();optimizer.step()
    check();rv,screen,local,global_rot=solve();after=float(error(screen).detach())
    report=dict(applied=False,source_image_error=before,result_image_error=after,
                observations=int(np.count_nonzero(weights)),method='visible arm pixel tracking; estimated ownership')
    if not np.isfinite(after) or after>before*.97:
        report['reason']='no meaningful image improvement'
        return base.copy(),report
    result=local.detach().numpy();global_rot=global_rot.detach().numpy()
    for wrist,elbow in [(20,18),(21,19)]:
        result[:,:,wrist]=global_rot[:,:,elbow].swapaxes(-1,-2)@world[:,:,wrist]
    report.update(applied=True,maximum_arm_correction_degrees=float(np.degrees(np.linalg.norm(rv.detach().numpy(),axis=-1)).max()))
    return result,report
