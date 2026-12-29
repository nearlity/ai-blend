"""Convert both interacting bodies to native Motion assets in one shared origin."""
import json,hashlib
from fractions import Fraction
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from smplx.lbs import lbs
import motion_asset
from motion_smplx import BODY_MAP,BODY_PARENTS,MODEL_TO_CANONICAL,canonical_fk
from interaction_runtime import paths
ROOT,component,runtime=paths()
Q=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
torch.set_num_threads(4)
state=torch.load(runtime/'models/checkpoints/hmr2/epoch=10-step=25000.ckpt',map_location='cpu',mmap=True,weights_only=False)['state_dict']
body={k[5:]:v for k,v in state.items() if k.startswith('smpl.')}
assert np.array_equal(body['parents'][:22].numpy(),BODY_PARENTS)

def contact_copy(path,data,rest,fps):
    """Derive contact corrections once; keep both inference inputs immutable."""
    from interaction_contacts import refine
    from people_worker import cancelled
    from storage import atomic_json
    target=ROOT/'pair-contact.npz';report_path=ROOT/'pair-contact.json'
    source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    if target.exists() or report_path.exists():
        report=json.loads(report_path.read_text(encoding='utf8'))
        if report['source_sha256']!=source_hash or report['version']!=1:
            raise ValueError('Contact result belongs to a different source')
        if report['result_sha256']!=hashlib.sha256(target.read_bytes()).hexdigest():
            raise ValueError('Contact result integrity check failed')
        with np.load(target) as saved:return dict(saved),target,report
    frames=len(data['pred_rotmat'])
    def geometry(rotations):
        meshes=[]
        with torch.inference_mode():
            for first in range(0,frames,12):
                cancelled(ROOT.parent);end=min(frames,first+12)
                vertices,_=lbs(torch.tensor(data['pred_shape'][first:end].reshape(-1,10)),
                    torch.tensor(rotations[first:end].reshape(-1,24,3,3)),body['v_template'],body['shapedirs'],
                    body['posedirs'],body['J_regressor'],body['parents'],body['lbs_weights'],pose2rot=False)
                meshes.append(vertices.reshape(end-first,2,6890,3).numpy())
        return np.concatenate(meshes)
    rotations,report=refine(data['pred_rotmat'],data['pred_cam_t'],np.asarray(rest),
        data['pred_verts']+data['pred_cam_t'][:,:,None],body['lbs_weights'].numpy(),fps,geometry,data['faces'])
    vertices=geometry(rotations)
    halpe=np.load(component/'source/data/smpl/J_regressor_halpe.npy')
    result=dict(data,pred_rotmat=rotations,pred_verts=vertices,pred_joints=halpe@vertices,
        pred_pose=Rotation.from_matrix(rotations.reshape(-1,3,3)).as_rotvec().reshape(frames,2,72).astype(np.float32))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=source_hash:raise RuntimeError('Contact source changed')
    temporary=ROOT/'pair-contact.tmp.npz'
    np.savez_compressed(temporary,**result);temporary.replace(target)
    report.update(version=1,source_sha256=source_hash,source=str(path),
                  result_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    atomic_json(report_path,report)
    return result,target,report


def export(variant,shared_origin=None):
    tracking=json.loads((ROOT/'tracking.json').read_text())
    fps=float(tracking['fps'])
    rate=Fraction(fps).limit_denominator(1001)
    path=ROOT/f'pair-{variant}.npz'
    with np.load(path) as saved:data=dict(saved)
    frames=len(data['pred_pose'])
    rest_vertices=[];rest_joints=[]
    reference_shape=np.median(data['pred_shape'],axis=0)
    for p in range(2):
        vertices=body['v_template']+torch.einsum('vci,i->vc',body['shapedirs'],torch.tensor(reference_shape[p]))
        rest_vertices.append(vertices.numpy());rest_joints.append((body['J_regressor']@vertices).numpy())
    contact=None
    if variant=='stable':
        data,path,contact=contact_copy(path,data,rest_joints,fps)
    # Keep the accepted contact trajectory. Image-space arm fitting can follow
    # the foreground person's joints through an occlusion, despite agreement
    # between detectors. Retain image_copy for isolated research, not exports.
    origin=(np.array(rest_joints)[:,0]+data['pred_cam_t'][0]).mean(0)
    origin[1]=(data['pred_verts'][0]+data['pred_cam_t'][0,:,None])[:,:,1].max()
    if shared_origin is not None:origin=np.asarray(shared_origin).copy()
    conversion=Q;offsets=np.zeros((frames,2));ground=None
    if variant=='stable':
        from interaction_floor import estimate
        basis,origin,offsets,ground=estimate(data['pred_verts']+data['pred_cam_t'][:,:,None],
                                            body['lbs_weights'].numpy(),tracking,origin)
        conversion=Q@basis
        (ROOT/'pair-ground.json').write_text(json.dumps(ground,indent=2),encoding='utf8')
    summary=[]
    for person in range(2):
        rest=rest_joints[person];world=data['pred_rotmat'][:,person,:22].copy()
        for j in range(1,22):world[:,j]=world[:,BODY_PARENTS[j]]@world[:,j]
        delta=conversion@world[:,BODY_MAP]@MODEL_TO_CANONICAL.T
        root=(rest[0]+data['pred_cam_t'][:,person]-origin)@conversion.T
        root[:,2]+=offsets[:,person]
        reference=np.zeros((52,3),np.float32)
        reference[:22]=rest[BODY_MAP]@MODEL_TO_CANONICAL.T
        reference[:22,2]-=rest_vertices[person][:,1].min()
        quat=np.zeros((frames,52,4),np.float32);quat[...,0]=1
        quat[:,:22]=Rotation.from_matrix(delta.reshape(-1,3,3)).as_quat()[:,[3,0,1,2]].reshape(frames,22,4)
        for f in range(1,frames):
            flip=np.sum(quat[f]*quat[f-1],-1)<0;quat[f,flip]*=-1
        valid=np.zeros((frames,52),bool);valid[:,:22]=True
        refquat=np.zeros((52,4),np.float32);refquat[:,0]=1
        refquat[:22]=Rotation.from_matrix(MODEL_TO_CANONICAL).as_quat()[[3,0,1,2]]
        arrays=dict(timestamps_s=np.arange(frames,dtype=np.float64)/fps,delta_world_quat=quat,rotation_valid=valid,root_position_m=root.astype(np.float32),root_valid=np.ones(frames,bool),reference_positions_m=reference,reference_world_quat=refquat,reference_valid=valid[0].copy(),confidence=np.zeros((frames,52),np.float32),confidence_valid=np.zeros((frames,52),bool),foot_contacts=np.full((frames,4),-1,np.int8),foot_anchors_m=np.zeros((frames,4,3),np.float32),foot_anchor_valid=np.zeros((frames,4),bool))
        samples=np.array([0,frames//2,frames-1]);rot=torch.tensor(data['pred_rotmat'][samples,person]);shape=torch.tensor(np.repeat(reference_shape[person][None],len(samples),axis=0))
        _,independent=lbs(shape,rot,body['v_template'],body['shapedirs'],body['posedirs'],body['J_regressor'],body['parents'],body['lbs_weights'],pose2rot=False)
        expected=(independent.numpy()[:,BODY_MAP]+data['pred_cam_t'][samples,person,None]-origin)@conversion.T
        expected[:,:,2]+=offsets[samples,person,None]
        actual=canonical_fk(delta[samples],root[samples],reference)
        error=float(np.max(np.linalg.norm(expected-actual,axis=-1)));assert error<2e-5,error
        meta=motion_asset.make_metadata(arrays,source=dict(type='video',sha256=hashlib.sha256(path.read_bytes()).hexdigest(),take=str(person+1),importer='closeint-0904267'),producer=dict(adapter='closeint_pair',version='1.0.0'),source_to_canonical=dict(origin_m=origin.tolist(),rotation_wxyz=Rotation.from_matrix(Q).as_quat()[[3,0,1,2]].tolist()),timing=dict(sampling='uniform',fps_num=rate.numerator,fps_den=rate.denominator),processing=dict(shared_pair_origin=True,estimated_frames=np.flatnonzero(data['estimated']).tolist() if 'estimated' in data else [],target_contact_validated=False),coverage=dict(rotation_source='model estimates, not measured ground truth',unavailable_fingers=list(motion_asset.JOINTS[22:])))
        parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]
        full_world=data['pred_rotmat'][:,person].copy()
        for j in range(1,24):full_world[:,j]=full_world[:,parents[j]]@full_world[:,j]
        for side,j in [('left',22),('right',23)]:
            index=motion_asset.JOINTS.index(side+'_middle_1');hand=motion_asset.JOINTS.index(side+'_hand')
            arrays['delta_world_quat'][:,index]=Rotation.from_matrix(conversion@full_world[:,j]@MODEL_TO_CANONICAL.T).as_quat()[:,[3,0,1,2]]
            for f in range(1,frames):
                if np.dot(arrays['delta_world_quat'][f-1,index],arrays['delta_world_quat'][f,index])<0:arrays['delta_world_quat'][f,index]*=-1
            arrays['rotation_valid'][:,index]=True;arrays['reference_valid'][index]=True
            arrays['reference_positions_m'][index]=arrays['reference_positions_m'][hand]
            arrays['reference_world_quat'][index]=Rotation.from_matrix(MODEL_TO_CANONICAL).as_quat()[[3,0,1,2]]
        meta['reference_hash']=motion_asset.reference_hash(arrays)
        meta['processing']['native_palm_channels']=True
        meta['source_to_canonical']['rotation_wxyz']=Rotation.from_matrix(conversion).as_quat()[[3,0,1,2]].tolist()
        if ground:meta['processing']['estimated_floor']=ground
        if contact:meta['processing']['estimated_contact_correction']=dict(version=contact['version'],source_sha256=contact['source_sha256'],root_unchanged=True)
        target=ROOT/'motion-assets'/variant/f'person-{person+1}'
        motion_asset.write_asset(target,meta,arrays)
        summary.append(dict(person=person+1,asset=str(target),fk_error_m=error))
    return summary,origin.tolist()


def image_copy(path,data,rest,fps):
    from interaction_pose_fit import refine
    from people_worker import cancelled
    from storage import atomic_json,file_hash
    observation_path=ROOT/'pair-observations.npz'
    if not observation_path.is_file():return data,path,None
    target=ROOT/'pair-visual.npz';record=ROOT/'pair-visual.json'
    provenance=dict(version=1,source_sha256=file_hash(path),observations_sha256=file_hash(observation_path))
    if target.exists() or record.exists():
        report=json.loads(record.read_text(encoding='utf8'))
        if report['source']!=provenance or report['sha256']!=file_hash(target):
            raise ValueError('画面校正缓存不匹配，请重新生成')
        with np.load(target) as saved:return dict(saved),target,report
    with np.load(observation_path) as saved:observations=dict(saved)
    center=np.stack([data['img_w'],data['img_h']],-1)/2
    rotation,report=refine(data['pred_rotmat'],data['pred_cam_t'],np.asarray(rest),data['pred_joints'],
        data['focal_length'],center,observations,fps,lambda:cancelled(ROOT.parent))
    vertices=[];n=len(rotation)
    with torch.inference_mode():
        for first in range(0,n,12):
            cancelled(ROOT.parent);end=min(n,first+12)
            v,_=lbs(torch.tensor(data['pred_shape'][first:end].reshape(-1,10)),torch.tensor(rotation[first:end].reshape(-1,24,3,3)),
                body['v_template'],body['shapedirs'],body['posedirs'],body['J_regressor'],body['parents'],body['lbs_weights'],pose2rot=False)
            vertices.append(v.reshape(end-first,2,6890,3).numpy())
    v=np.concatenate(vertices);halpe=np.load(component/'source/data/smpl/J_regressor_halpe.npy')
    output=dict(data,pred_rotmat=rotation,pred_verts=v,pred_joints=halpe@v,
                pred_pose=Rotation.from_matrix(rotation.reshape(-1,3,3)).as_rotvec().reshape(n,2,72).astype(np.float32))
    if file_hash(path)!=provenance['source_sha256']:raise RuntimeError('Source changed during image fit')
    temp=target.with_suffix('.tmp.npz');np.savez_compressed(temp,**output);temp.replace(target)
    report.update(source=provenance,sha256=file_hash(target));atomic_json(record,report)
    return output,target,report
