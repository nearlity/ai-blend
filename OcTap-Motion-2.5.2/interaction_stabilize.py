"""Pose-preserving temporal fit, followed by root-only soft contact correction.

Never modifies the input. All changes are explicit and source-hashed. The
contact solver cannot change joint angles; bounded foot IK runs separately.
"""
import os,sys,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.linalg import solve
from scipy.interpolate import BSpline

from interaction_runtime import paths
ROOT,_,_=paths()

def project_rotation(matrix):
    u,_,vt=np.linalg.svd(matrix)
    u[...,:,-1]*=np.linalg.det(u@vt)[...,None]
    return u@vt

def smooth_trajectory(values,strength=32.,weights=None):
    n=len(values);flat=np.asarray(values,dtype=np.float64).reshape(n,-1)
    d=np.diff(np.eye(n),n=2,axis=0)
    w=np.ones(n) if weights is None else weights
    # Endpoints are observations, not arbitrary constant padding.
    a=np.diag(w)+strength*(d.T@d)
    return solve(a,w[:,None]*flat,assume_a='pos').reshape(values.shape)

def smooth_rotations(rotations,strength=32.):
    n=len(rotations);flat=rotations.reshape(n,-1,3,3).astype(np.float64)
    result=np.empty_like(flat)
    for j in range(flat.shape[1]):
        raw=flat[:,j];weights=np.ones(n)
        for _ in range(3):
            candidate=project_rotation(smooth_trajectory(raw,strength,weights))
            # Downweight isolated implausible observations, with an explicit
            # angle budget. This does not decide whether hidden poses are true.
            error=Rotation.from_matrix(candidate@raw.transpose(0,2,1)).magnitude()
            weights=np.minimum(1.,np.deg2rad(10)/np.maximum(error,1e-9))
        result[:,j]=candidate
    return result.reshape(rotations.shape).astype(np.float32)

def metrics(rot,trans,joints):
    delta=rot[1:]@rot[:-1].swapaxes(-1,-2)
    vel=Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(delta.shape[:-2]+(3,))
    angular=np.linalg.norm(vel,axis=-1)*180/np.pi
    accel=np.linalg.norm(np.diff(vel,axis=0),axis=-1)*180/np.pi
    world=joints+trans[:,:,None]
    def stat(a):return dict(max=float(np.max(a)),p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)))
    return dict(rotation_step_degrees=stat(angular),rotation_accel_degrees_per_frame2=stat(accel),root_step_m=stat(np.linalg.norm(np.diff(trans,axis=0),axis=-1)),root_accel_m_per_frame2=stat(np.linalg.norm(np.diff(trans,n=2,axis=0),axis=-1)),joint_step_m=stat(np.linalg.norm(np.diff(world,axis=0),axis=-1)),joint_accel_m_per_frame2=stat(np.linalg.norm(np.diff(world,n=2,axis=0),axis=-1)))

def self_test():
    n=121;t=np.linspace(0,1,n)
    constant=Rotation.from_rotvec([.3,-.2,1.]).as_matrix()
    c=np.broadcast_to(constant,(n,2,24,3,3)).copy()
    assert np.max(np.abs(smooth_rotations(c)-c))<1e-6
    moving=Rotation.from_rotvec(t[:,None]*[0.,0.,1.]).as_matrix()[:,None,None]
    sm=smooth_rotations(moving)
    error=Rotation.from_matrix((sm@moving.swapaxes(-1,-2)).reshape(-1,3,3)).magnitude()
    assert np.max(error)<np.deg2rad(.1)
    spike=np.repeat(np.eye(3)[None],n,axis=0);spike[n//2]=Rotation.from_euler('x',150,degrees=True).as_matrix()
    filtered=smooth_rotations(spike[:,None,None])[:,0,0]
    assert Rotation.from_matrix(filtered).magnitude().max()<np.deg2rad(5)
    assert np.linalg.det(filtered).min()>.99999
    p=np.c_[t,2*t,np.ones(n)];assert np.max(abs(smooth_trajectory(p)-p))<1e-9
    return dict(constant=True,constant_velocity_max_error_degrees=float(np.degrees(error.max())),isolated_spike_remaining_degrees=float(np.degrees(Rotation.from_matrix(filtered).magnitude().max())),proper_rotations=True,linear_translation=True)

def run(case,variant):
    import torch,faulthandler
    from interaction_infer import LocalSMPL,matrix_to_axis_angle
    faulthandler.cancel_dump_traceback_later()
    from smplx.lbs import lbs
    from interaction_surface import WindingSurface
    out=ROOT/f'{case}-{variant}.npz'
    if out.exists():raise FileExistsError(out)
    path=ROOT/f'{case}-repaired.npz';data=dict(np.load(path));source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    before=metrics(data['pred_rotmat'],data['pred_cam_t'],data['pred_joints'])
    fps=float(json.loads((ROOT/'tracking.json').read_text())['fps'])
    strength=32.*(fps/24.)**4
    rotation=smooth_rotations(data['pred_rotmat'],strength)
    trans=smooth_trajectory(data['pred_cam_t'],strength).astype(np.float32)
    body=LocalSMPL().cuda();s=body.body;n=len(rotation)
    meshes=[];joints=[]
    with torch.inference_mode():
        for start in range(0,n,16):
            end=min(n,start+16)
            v,_=lbs(torch.tensor(data['pred_shape'][start:end].reshape(-1,10),device='cuda'),torch.tensor(rotation[start:end].reshape(-1,24,3,3),device='cuda'),s['v_template'],s['shapedirs'],s['posedirs'],s['J_regressor'],s['parents'],s['lbs_weights'],pose2rot=False)
            v=v.reshape(end-start,2,6890,3);meshes.append(v.cpu().numpy());joints.append((body.halpe@v).cpu().numpy())
    vertices=np.concatenate(meshes);halpe=np.concatenate(joints)
    # Symmetric outward displacement in the camera's horizontal x/z plane.
    # Keep vertical placement, the pair's center, and all local poses fixed.
    direction=(trans[:,0]-trans[:,1]);direction[:,1]=0
    direction=smooth_trajectory(direction,128)
    length=np.linalg.norm(direction,axis=-1);assert length.min()>.02
    direction=(direction/length[:,None]).astype(np.float32)
    knots=np.r_[[0]*4,np.arange(12,n-1,12),[n-1]*4].astype(float)
    basis=BSpline.design_matrix(np.arange(n),knots,3).toarray().astype(np.float32)
    B=torch.tensor(basis,device='cuda');axis=torch.tensor(direction,device='cuda')
    # Each person's offset is bounded to half the configured pair budget.
    planar=True
    parameter=torch.nn.Parameter(torch.zeros((B.shape[1],2),device='cuda') if planar else torch.full((B.shape[1],),-3.,device='cuda'))
    optimizer=torch.optim.Adam([parameter],lr=.13)
    base=torch.tensor(vertices+trans[:,:,None],device='cuda')
    surface=WindingSurface(torch.tensor(body.faces,dtype=torch.long,device='cuda'))
    history=[];steps=120;started=time.monotonic()
    separation_max=.28
    tolerance=.02
    contact_top_weight=.25
    def contact_displacement():
        if planar:
            xy=B@torch.tanh(parameter)*(separation_max*.5)
            xy=xy*torch.minimum(torch.ones_like(xy[:,:1]),(separation_max*.5)/xy.norm(dim=-1,keepdim=True).clamp_min(1e-8))
            return torch.stack([xy[:,0],torch.zeros_like(xy[:,0]),xy[:,1]],-1)
        sep=B@(torch.sigmoid(parameter)*separation_max)
        return sep[:,None]*axis*.5
    from people_worker import cancelled
    for step in range(steps):
        cancelled(ROOT.parent)
        optimizer.zero_grad();displacement=contact_displacement()
        total=0.;worst=0.
        for start in range(0,n,12):
            stop=min(n,start+12)
            delta=displacement[start:stop,None,None]*torch.tensor([1.,-1.],device='cuda')[None,:,None,None]
            current=base[start:stop]+delta
            signed,_=surface.distance(current,current[:,:,::2])
            penetration=torch.relu(-signed-tolerance)
            # Soft contact target, never allowed to distort pose.
            error=(penetration/.02).square()
            loss=(error.mean()+contact_top_weight*error.topk(16,dim=-1).values.mean())*(stop-start)/n
            loss.backward(retain_graph=True);total+=float(loss.detach());worst=max(worst,float(torch.relu(-signed.detach()).max()))
        regularizer=.03*(2*displacement.norm(dim=-1)/.12).square().mean()+2*(torch.diff(displacement,n=2,dim=0)/.001).square().mean()
        regularizer.backward();optimizer.step()
        record=dict(step=step,contact=total,regularizer=float(regularizer.detach()),max_penetration_m=worst,elapsed_seconds=time.monotonic()-started);history.append(record)
        if step%20==0 or step==steps-1:print(case,record,flush=True)
    with torch.no_grad():
        offset=contact_displacement().cpu().numpy()
    separation=2*np.linalg.norm(offset,axis=-1)
    final_trans=trans+offset[:,None]*np.array([1.,-1.],np.float32)[None,:,None]
    assert np.max(np.abs(final_trans.mean(1)-trans.mean(1)))<1e-6
    assert np.array_equal(final_trans[:,:,1],trans[:,:,1])
    from interaction_feet import refine
    rest=[]
    for p in range(2):
        v=s['v_template']+torch.einsum('vci,i->vc',s['shapedirs'],torch.as_tensor(data['pred_shape'][0,p],device='cuda'))
        rest.append((s['J_regressor']@v).cpu().numpy())
    rotation,foot_report=refine(rotation,final_trans,np.asarray(rest),fps)
    meshes=[];joints=[]
    with torch.inference_mode():
        for start in range(0,n,16):
            end=min(n,start+16)
            v,_=lbs(torch.tensor(data['pred_shape'][start:end].reshape(-1,10),device='cuda'),torch.tensor(rotation[start:end].reshape(-1,24,3,3),device='cuda'),s['v_template'],s['shapedirs'],s['posedirs'],s['J_regressor'],s['parents'],s['lbs_weights'],pose2rot=False)
            v=v.reshape(end-start,2,6890,3);meshes.append(v.cpu().numpy());joints.append((body.halpe@v).cpu().numpy())
    vertices=np.concatenate(meshes);halpe=np.concatenate(joints)
    pose_difference=np.degrees(Rotation.from_matrix((rotation@data['pred_rotmat'].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude())
    report=dict(source_sha256=source_hash,source=str(path),variant=variant,strength=strength,soft_contact_tolerance_m=tolerance,maximum_added_pair_separation_m=separation_max,actual_added_pair_separation_m=float(separation.max()),rotations_unchanged_by_contact=True,shared_center_preserved=True,vertical_contact_displacement_zero=True,before=before,after=metrics(rotation,final_trans,halpe),temporal_only=metrics(rotation,trans,halpe),pose_adjustment_degrees=dict(max=float(pose_difference.max()),p95=float(np.percentile(pose_difference,95))),contact_history=history,self_tests=self_test(),status='experimental; requires visual and target-rig validation')
    report['feet']=foot_report
    report['contact_mode']='planar' if planar else 'outward'
    report['contact_top_weight']=contact_top_weight
    data.update(pred_rotmat=rotation,pred_cam_t=final_trans,pred_pose=matrix_to_axis_angle(torch.tensor(rotation)).reshape(n,2,72).numpy(),pred_verts=vertices,pred_joints=halpe)
    assert np.isfinite(final_trans).all() and np.isfinite(rotation).all()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==source_hash
    np.savez_compressed(out,**data)
    (ROOT/f'{case}-{variant}.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('DONE',case,variant,json.dumps({k:report[k] for k in ['before','after','pose_adjustment_degrees']}),flush=True)

