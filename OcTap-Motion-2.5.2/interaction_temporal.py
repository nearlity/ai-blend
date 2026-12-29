"""Experimental temporal selection of independently inferred overlapping windows."""
from interaction_infer import ROOT,BACKBONE,LocalSMPL,matrix_to_axis_angle
from interaction_windows import angle
import numpy as np,torch,json,sys,os

def run(case):
    # Load compressed arrays once; indexing NpzFile in each candidate would
    # repeatedly decompress the entire sequence thousands of times.
    with np.load(ROOT/f'{case}-windows.npz') as archive:cache={k:archive[k] for k in archive.files}
    n=int(cache['starts'][-1])+16
    source=np.load(ROOT/f"{case}-features-{BACKBONE}.npz");slots=[[] for _ in range(n)]
    for wi,start in enumerate(cache['starts']):
        for t in range(16):
            slots[start+t].append((wi,t))
    arrays=[];unaries=[]
    identity=True
    if identity:
        slots=[[(i,t,flip) for i,t in entries for flip in [False,True]] for entries in slots]
    else:
        slots=[[(i,t,False) for i,t in entries] for entries in slots]
    for f,entries in enumerate(slots):
        a={k:np.asarray([cache[k][i,t][::-1] if flip else cache[k][i,t] for i,t,flip in entries]) for k in ['pred_rotmat','pred_cam_t','pred_shape','pred_joints']}
        r=a['pred_rotmat'];j=a['pred_joints']+a['pred_cam_t'][:,:,None]
        duplicate=(angle(r[:,0,0],r[:,1,0])<np.radians(60))&(np.median(np.linalg.norm(j[:,0]-j[:,1],axis=-1),axis=-1)<.12)&(np.linalg.norm(a['pred_cam_t'][:,0]-a['pred_cam_t'][:,1],axis=-1)<.1)
        # Majority agreement is only a weak prior; time continuity can override
        # a whole window whose ambiguous input produced the wrong orientation.
        disagreement=angle(r[:,None,:,0],r[None,:,:,0]).mean(-1).mean(-1)
        edge=np.asarray([1/min(t+1,16-t) for _,t,_ in entries])
        unary=duplicate*6+disagreement*.05+edge*.02
        if identity:
            focal=float(np.hypot(source['img_w'][f,0],source['img_h'][f,0]))
            projected=j[...,:2]/j[...,2:]*focal+np.array([source['img_w'][f,0],source['img_h'][f,0]])/2
            center=(projected.max(-2)+projected.min(-2))/2
            unary+=np.sum(((center-source['center'][f])/source['scale'][f,:,None]/200)**2,axis=(-1,-2))*.2
            if f==0:unary+=np.array([flip for _,_,flip in entries])*100
        unaries.append(unary)
        arrays.append(a)
    costs=unaries[0].copy();back=[]
    for f in range(1,n):
        p,q=arrays[f-1],arrays[f]
        difference=angle(p['pred_rotmat'][:,None],q['pred_rotmat'][None,:])
        roots=difference[:,:, :,0].mean(-1)
        limbs=difference[:,:,:,1:22].mean(axis=(-1,-2))
        translation=np.linalg.norm(p['pred_cam_t'][:,None]-q['pred_cam_t'][None,:],axis=-1).mean(-1)
        transition=4*roots**2+limbs**2+12*translation**2
        all_cost=costs[:,None]+transition
        prev=all_cost.argmin(0);back.append(prev)
        costs=all_cost[prev,np.arange(len(prev))]+unaries[f]
    selected=[int(costs.argmin())]
    for b in reversed(back):selected.append(int(b[selected[-1]]))
    selected=selected[::-1]
    rotations=np.asarray([a['pred_rotmat'][k] for a,k in zip(arrays,selected)])
    positions=np.asarray([a['pred_cam_t'][k] for a,k in zip(arrays,selected)])
    shapes=np.asarray([a['pred_shape'][k] for a,k in zip(arrays,selected)])
    # Small centered filter on SO(3), not axis-angle vectors. No interpolation
    # across a large orientation discontinuity; those remain visible failures.
    original=rotations.copy();trans=positions.copy()
    for f in range(n):
        ix=np.arange(max(0,f-2),min(n,f+3));w=np.array([1,2,3,2,1])[ix-f+2].astype(float)
        valid=angle(original[ix,:,0],original[f,:,0]).max(-1)<np.radians(45)
        ix=ix[valid];w=w[valid];w/=w.sum()
        mean=np.einsum('n,najkl->ajkl',w,original[ix]);u,_,vt=np.linalg.svd(mean)
        fix=np.zeros_like(mean);fix[...,0,0]=fix[...,1,1]=1;fix[...,2,2]=np.linalg.det(u@vt)
        rotations[f]=u@fix@vt;positions[f]=np.einsum('n,naj->aj',w,trans[ix])
    shapes=np.repeat(np.median(shapes,axis=0)[None],n,axis=0).astype(np.float32)
    poses=matrix_to_axis_angle(torch.from_numpy(rotations)).reshape(n,2,72).numpy()
    body=LocalSMPL().cuda();meshes=[];joints=[]
    for start in range(0,n,16):
        m=min(16,n-start)
        with torch.inference_mode():v,j=body(torch.as_tensor(shapes[start:start+m].reshape(-1,10),device='cuda'),torch.as_tensor(poses[start:start+m].reshape(-1,72),device='cuda'),torch.zeros(m*2,3,device='cuda'))
        meshes.append(v.reshape(m,2,6890,3).cpu().numpy());joints.append(j.reshape(m,2,26,3).cpu().numpy())
    result=dict(pred_rotmat=rotations,pred_cam_t=positions,pred_shape=shapes,pred_pose=poses,pred_verts=np.concatenate(meshes),pred_joints=np.concatenate(joints),faces=body.faces,focal_length=np.hypot(source['img_w'],source['img_h']),img_w=source['img_w'],img_h=source['img_h'])
    variant='identity' if identity else 'temporal'
    np.savez_compressed(ROOT/f'{case}-{variant}.npz',**result)
    jump=np.degrees(angle(rotations[1:,:,0],rotations[:-1,:,0])).max(-1)
    report=dict(frames=n,selected_window=[int(cache['starts'][slots[f][i][0]]) for f,i in enumerate(selected)],root_jumps_over_40_degrees=[int(i+1) for i in np.flatnonzero(jump>40)],max_root_jump_deg=float(jump.max()),max_root_translation_step_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=-1).max()),mode='experiment, no automatic acceptance')
    report['reassigned_prediction_frames']=[f for f,i in enumerate(selected) if slots[f][i][2]]
    (ROOT/f'{case}-{variant}.json').write_text(json.dumps(report,indent=2))
    print(case,report['root_jumps_over_40_degrees'],report['max_root_jump_deg'],flush=True)

