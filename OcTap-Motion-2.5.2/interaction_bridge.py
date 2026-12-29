"""Bounded bridge of a short ambiguous identity island; original stays intact."""
from interaction_infer import ROOT,LocalSMPL,matrix_to_axis_angle
from interaction_windows import angle
from scipy.spatial.transform import Rotation,Slerp
import numpy as np,json,torch,sys

def run(case):
    fps=float(json.loads((ROOT/'tracking.json').read_text())['fps'])
    a=dict(np.load(ROOT/f'{case}-identity.npz'))
    record=json.loads((ROOT/f'{case}-identity.json').read_text())
    flags=np.zeros(len(a['pred_pose']),bool);flags[record['reassigned_prediction_frames']]=True
    changes=np.diff(np.pad(flags.astype(int),(1,1)))
    spans=list(zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)))
    bridged=[];rejected=[];estimated=np.zeros(len(flags),bool)
    for start,end in spans:
        lo=int(start)-4;hi=int(end)+4
        if lo<0 or hi>=len(flags) or (hi-lo)/fps>1.5:
            rejected.append([int(start),int(end),'unbounded or too long']);continue
        # These limits reject major endpoint disagreement; they do not establish
        # accuracy of unseen motion. Every synthesized frame is explicitly marked.
        endpoint_angle=float(np.degrees(angle(a['pred_rotmat'][lo,:,0],a['pred_rotmat'][hi,:,0])).max())
        endpoint_step=float(np.linalg.norm(a['pred_cam_t'][hi]-a['pred_cam_t'][lo],axis=-1).max())
        if endpoint_angle>80 or endpoint_step>.6:
            rejected.append([int(start),int(end),'endpoint disagreement',endpoint_angle,endpoint_step]);continue
        indices=np.arange(lo+1,hi);t=(indices-lo)/(hi-lo)
        for p in range(2):
            for j in range(24):
                r=Rotation.from_matrix(a['pred_rotmat'][[lo,hi],p,j])
                a['pred_rotmat'][indices,p,j]=Slerp([0,1],r)(t).as_matrix()
        # Smoothstep preserves the two endpoint poses and translations exactly.
        t=t*t*(3-2*t)
        a['pred_cam_t'][indices]=(1-t[:,None,None])*a['pred_cam_t'][lo]+t[:,None,None]*a['pred_cam_t'][hi]
        estimated[indices]=True
        bridged.append(dict(first=int(indices[0]),last=int(indices[-1]),seconds=len(indices)/fps,endpoint_angle_deg=endpoint_angle,endpoint_translation_m=endpoint_step))
    n=len(flags);a['pred_pose']=matrix_to_axis_angle(torch.from_numpy(a['pred_rotmat'])).reshape(n,2,72).numpy()
    body=LocalSMPL().cuda();meshes=[];joints=[]
    for start in range(0,n,16):
        m=min(16,n-start)
        with torch.inference_mode():v,j=body(torch.as_tensor(a['pred_shape'][start:start+m].reshape(-1,10),device='cuda'),torch.as_tensor(a['pred_pose'][start:start+m].reshape(-1,72),device='cuda'),torch.zeros(m*2,3,device='cuda'))
        meshes.append(v.reshape(m,2,6890,3).cpu().numpy());joints.append(j.reshape(m,2,26,3).cpu().numpy())
    a['pred_verts']=np.concatenate(meshes);a['pred_joints']=np.concatenate(joints);a['estimated']=estimated
    jump=np.degrees(angle(a['pred_rotmat'][1:,:,0],a['pred_rotmat'][:-1,:,0])).max(-1)
    result=dict(bridged=bridged,rejected=rejected,max_root_rotation_step_deg=float(jump.max()),max_root_translation_step_m=float(np.linalg.norm(np.diff(a['pred_cam_t'],axis=0),axis=-1).max()),unmodified_unflagged_rotations=bool(np.array_equal(a['pred_rotmat'][~estimated],np.load(ROOT/f'{case}-identity.npz')['pred_rotmat'][~estimated])),mode='experimental short estimated bridge, not ground truth')
    np.savez_compressed(ROOT/f'{case}-repaired.npz',**a)
    (ROOT/f'{case}-repaired.json').write_text(json.dumps(result,indent=2));print(case,result,flush=True)

