"""Research: overlapping joint inference, robust rotation consensus, constant shape."""
from interaction_infer import ROOT,COMPONENT,BACKBONE,LocalSMPL,interhuman_diffusion,matrix_to_rotation_6d,axis_angle_to_matrix,matrix_to_axis_angle
import torch,numpy as np,json,sys,gc,os

def angle(a,b):
    return np.arccos(np.clip((np.sum(a*b,axis=(-1,-2))-1)/2,-1,1))

def run(case):
    source=dict(np.load(ROOT/f"{case}-features-{BACKBONE}.npz"))
    source['focal_length']=np.hypot(source['img_w'],source['img_h'])
    n=len(source['features']);model=interhuman_diffusion(LocalSMPL(),frame_length=16).cuda().eval()
    state=torch.load(COMPONENT/'models/closeint.pt',map_location='cuda',weights_only=False)['model']
    model.load_state_dict(state,strict=True)
    windows=[];slots=[[] for _ in range(n)]; raw=[]
    starts=sorted(set(list(range(0,n-15,4))+[n-16]))
    from people_worker import cancelled
    for start in starts:
        cancelled(ROOT.parent)
        torch.manual_seed(20261114+start)
        data={k:torch.as_tensor(v[start:start+16],dtype=torch.float32,device='cuda')[None] for k,v in source.items() if k not in ['hmr_shape','hmr_cam']}
        data['init_pose_6d']=matrix_to_rotation_6d(axis_angle_to_matrix(data['init_pose'].reshape(-1,3))).reshape(1,16,2,144)
        for k in ['center','scale','img_w','img_h','focal_length']:data[k]=data[k].reshape((-1,2) if k=='center' else (-1,))
        data['keypoints']=torch.zeros(32,26,3,device='cuda');data['pred_keypoints']=data['keypoints'];data['single_person']=torch.zeros(1,16,device='cuda')
        with torch.inference_mode():pred=model(data)
        arrays={k:pred[k].reshape(16,2,*pred[k].shape[1:]).cpu().numpy() for k in ['pred_rotmat','pred_cam_t','pred_shape','pred_joints']}
        raw.append(arrays)
        j=arrays['pred_joints']+arrays['pred_cam_t'][:,:,None]
        dist=np.median(np.linalg.norm(j[:,0]-j[:,1],axis=-1),axis=-1)
        roots=arrays['pred_rotmat'][:,:,0]
        root_dist=np.linalg.norm(arrays['pred_cam_t'][:,0]-arrays['pred_cam_t'][:,1],axis=-1)
        # Require almost coincident whole bodies, not merely same-direction
        # poses (a real back hug can have two people facing the same way).
        duplicate=(angle(roots[:,0],roots[:,1])<np.radians(60))&(dist<.12)&(root_dist<.10)
        for t in range(16):
            slots[start+t].append(dict(rot=arrays['pred_rotmat'][t],trans=arrays['pred_cam_t'][t],shape=arrays['pred_shape'][t],bad=bool(duplicate[t]),weight=min(t+1,16-t)))
        windows.append({'start':start,'duplicate_frames':[start+int(t) for t in np.flatnonzero(duplicate)]})
        print(case,'window',start,flush=True)
    np.savez_compressed(ROOT/f'{case}-windows.npz',starts=starts,**{k:np.array([a[k] for a in raw]) for k in raw[0]})
    rotations=[];positions=[];shapes=[];rejected=[];unresolved=[]
    for frame,values in enumerate(slots):
        good=[v for v in values if not v['bad']]
        if not good:good=values;unresolved.append(frame)
        rots=np.array([v['rot'] for v in good]);roots=rots[:,:,0]
        cost=angle(roots[:,None],roots[None,:]).mean(axis=-1)
        center=int(cost.sum(axis=1).argmin());keep=cost[center]<np.radians(60)
        weights=np.array([v['weight'] for v in good])[keep].astype(float);weights/=weights.sum()
        average=np.einsum('n,najkl->ajkl',weights,rots[keep])
        u,_,vt=np.linalg.svd(average);fix=np.zeros_like(average);fix[...,0,0]=1;fix[...,1,1]=1;fix[...,2,2]=np.linalg.det(u@vt)
        rotations.append(u@fix@vt)
        positions.append(np.einsum('n,naj->aj',weights,np.array([v['trans'] for v in good])[keep]))
        shapes.append(np.einsum('n,naj->aj',weights,np.array([v['shape'] for v in good])[keep]))
        rejected.append(len(values)-int(keep.sum()))
    rotations=np.asarray(rotations,dtype=np.float32);positions=np.asarray(positions,dtype=np.float32)
    shapes=np.repeat(np.median(shapes,axis=0)[None],n,axis=0).astype(np.float32)
    poses=matrix_to_axis_angle(torch.from_numpy(rotations)).reshape(n,2,72).numpy()
    output={'pred_rotmat':rotations,'pred_pose':poses,'pred_shape':shapes,'pred_cam_t':positions,
            'faces':model.smpl.faces,'focal_length':source['focal_length'],'img_w':source['img_w'],'img_h':source['img_h']}
    meshes=[];joints=[]
    for start in range(0,n,16):
        m=min(16,n-start)
        with torch.inference_mode():v,j=model.smpl(torch.as_tensor(shapes[start:start+m].reshape(-1,10),device='cuda'),torch.as_tensor(poses[start:start+m].reshape(-1,72),device='cuda'),torch.zeros(m*2,3,device='cuda'))
        meshes.append(v.reshape(m,2,6890,3).cpu().numpy());joints.append(j.reshape(m,2,26,3).cpu().numpy())
    output['pred_verts']=np.concatenate(meshes);output['pred_joints']=np.concatenate(joints)
    assert all(np.isfinite(x).all() for x in output.values())
    np.savez_compressed(ROOT/f'{case}-consensus.npz',**output)
    (ROOT/f'{case}-consensus.json').write_text(json.dumps({'frames':n,'windows':windows,'rejected_window_predictions_per_frame':rejected,'all_windows_ambiguous_frames':unresolved,'shape':'per-person temporal median','frame_window':16,'stride':4,'mode':'experiment, no automatic acceptance'},indent=2))
    del model;gc.collect();torch.cuda.empty_cache()

