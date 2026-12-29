"""CPU conversion of cached SMPL-X rotations to the project's Motion v1.

The body estimator is not executed here. World rotations are composed from its
local axis angles, preserving twist and head orientation. Contact correction is
bounded and uses cached image observations; model confidence alone is not ground
truth. All algorithms in this module are local implementations.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from . import motion_asset, motion_fingers
except ImportError:
    import motion_asset
    import motion_fingers


VERSION = '2.0.0'
BODY_MAP = np.array([0,3,6,9,12,15,13,16,18,20,14,17,19,21,1,4,7,10,2,5,8,11])
FINGER_MAP = np.array([37,38,39,25,26,27,28,29,30,34,35,36,31,32,33,
                      52,53,54,40,41,42,43,44,45,49,50,51,46,47,48])
BODY_PARENTS = np.array([-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19])
# The estimator's gravity frame faces -Z at rest. The model's native T faces +Z.
MODEL_TO_GRAVITY_REFERENCE = np.diag([-1.,1.,-1.])
MODEL_TO_CANONICAL = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
WORLD_TO_CANONICAL = MODEL_TO_CANONICAL @ MODEL_TO_GRAVITY_REFERENCE


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1024*1024),b''):
            digest.update(data)
    return digest.hexdigest()


def _array(value):
    if hasattr(value,'detach'):
        value=value.detach().cpu().numpy()
    data=np.asarray(value,dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite SMPL-X cache values')
    return data


def read_cache(path):
    """Read tensor-only output from the installed estimator, never arbitrary pickle."""
    import torch
    path=Path(path)
    if not path.is_file() or path.stat().st_size>256*1024*1024:
        raise ValueError('Missing or oversized body cache')
    raw=torch.load(path,map_location='cpu',weights_only=True)
    result={}
    for key in ('smpl_params_global','smpl_params_incam'):
        values={name:_array(raw[key][name]) for name in ('body_pose','global_orient','transl','betas')}
        count=len(values['body_pose'])
        if not 1<=count<=motion_asset.MAX_FRAMES:
            raise ValueError('Body frame count out of range')
        for name,width in [('body_pose',63),('global_orient',3),('transl',3),('betas',10)]:
            if values[name].shape!=(count,width):
                raise ValueError('Unexpected body parameter: '+name)
        result[key]=values
    count=len(result['smpl_params_global']['body_pose'])
    if len(result['smpl_params_incam']['body_pose'])!=count:
        raise ValueError('Camera and world cache lengths disagree')
    for name,shape in [('K_fullimg',(count,3,3)),('kp2d',(count,17,3))]:
        result[name]=_array(raw[name])
        if result[name].shape!=shape:
            raise ValueError('Unexpected cache array: '+name)
    logits=_array(raw['net_outputs']['static_conf_logits']).reshape(count,-1)
    if logits.shape[1]<4:
        raise ValueError('Missing foot-static evidence')
    result['static_probability']=1/(1+np.exp(-np.clip(logits[:,:4],-60,60)))
    result['source_sha256']=file_hash(path)
    return result


def model_reference(model_path, betas):
    """Obtain only rest geometry from the user's licensed local model on CPU."""
    import torch
    import smplx
    torch.set_num_threads(min(4,torch.get_num_threads()))
    model=smplx.create(str(model_path),model_type='smplx',use_pca=False,
                       flat_hand_mean=True,batch_size=1)
    with torch.no_grad():
        rest=model(betas=torch.as_tensor(betas[:1],dtype=torch.float32),return_verts=True)
    joints=rest.joints[0,:55].detach().cpu().numpy().astype(np.float64)
    vertices=rest.vertices[0].detach().cpu().numpy().astype(np.float64)
    if not np.array_equal(model.parents[:22].cpu().numpy(),BODY_PARENTS):
        raise ValueError('Unexpected SMPL-X body hierarchy')
    return joints, float(vertices[:,1].min())


def compose_body(parameters, rest):
    count=len(parameters['body_pose'])
    aa=np.concatenate((parameters['global_orient'][:,None],parameters['body_pose'].reshape(count,21,3)),axis=1)
    local=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(count,22,3,3)
    world=local.copy()
    joints=np.zeros((count,22,3),dtype=np.float64)
    joints[:,0]=rest[0]+parameters['transl']
    for index in range(1,22):
        parent=BODY_PARENTS[index]
        world[:,index]=world[:,parent]@local[:,index]
        joints[:,index]=joints[:,parent]+np.einsum('tij,j->ti',world[:,parent],rest[index]-rest[parent])
    return world,joints


def rotation_between(source,target):
    source=np.asarray(source,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
    source=source/max(np.linalg.norm(source),1e-12);target=target/max(np.linalg.norm(target),1e-12)
    cross=np.cross(source,target);s=float(np.linalg.norm(cross));c=float(np.clip(source@target,-1,1))
    if s<1e-10:
        if c>0:return np.eye(3)
        axis=np.cross(source,np.eye(3)[np.argmin(np.abs(source))]);axis/=np.linalg.norm(axis)
        return Rotation.from_rotvec(axis*np.pi).as_matrix()
    return Rotation.from_rotvec(cross/s*np.arctan2(s,c)).as_matrix()


def align_limb_reference(delta,reference,observed_positions,confidence=None):
    """Calibrate constant limb axes between SMPL-X and regressed joint centers.

    The 24-point regressor and native model joint centers are not anatomically
    identical. A stable median offset fixes their rest-axis convention, without
    replacing per-frame rotations, suppressing twist, or fitting torso/head.
    No correction is applied for large or inconsistent evidence.
    """
    result=delta.copy();report={}
    for parent,child in ((7,8),(8,9),(11,12),(12,13),(14,15),(15,16),(18,19),(19,20)):
        vectors=observed_positions[:,child]-observed_positions[:,parent]
        norms=np.linalg.norm(vectors,axis=1)
        valid=norms>1e-6
        if confidence is not None:valid&=np.minimum(confidence[:,parent],confidence[:,child])>.5
        if np.count_nonzero(valid)<3:continue
        local=np.einsum('tji,tj->ti',delta[valid,parent],vectors[valid]/norms[valid,None])
        center=np.median(local,axis=0);center/=max(np.linalg.norm(center),1e-8)
        spread=float(np.rad2deg(np.arccos(np.clip(local@center,-1,1))).max())
        correction=rotation_between(reference[child]-reference[parent],center)
        degrees=float(np.rad2deg(Rotation.from_matrix(correction).magnitude()))
        accepted=degrees<=15 and spread<=15
        if accepted:result[:,parent]=result[:,parent]@correction
        report[motion_asset.JOINTS[parent]]={'applied':bool(accepted),'degrees':degrees,
                                             'max_axis_variation_deg':spread,'frames':int(valid.sum())}
    return result,report


def canonical_fk(delta, root, reference):
    points=np.zeros((len(delta),22,3),dtype=np.float64)
    points[:,0]=root
    for index in range(1,22):
        parent=motion_asset.PARENTS[index]
        points[:,index]=points[:,parent]+np.einsum('tij,j->ti',delta[:,parent],reference[index]-reference[parent])
    return points


def foot_offsets(reference, side):
    foot=16 if side==0 else 20
    length=float(np.linalg.norm(reference[foot+1]-reference[foot]))
    # Heel/forefoot are geometric proxies. They are never labeled measured soles.
    return np.array([[0.,length*.22,-length*.25],reference[foot+1]-reference[foot]])


def foot_points(delta,root,reference):
    joints=canonical_fk(delta,root,reference)
    return np.stack([joints[:,j,None]+np.einsum('tij,kj->tki',delta[:,j],foot_offsets(reference,s))
                     for s,j in enumerate((16,20))],axis=1)


def _segments(mask,minimum=3):
    bounds=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return [(int(a),int(b)) for a,b in zip(bounds[::2],bounds[1::2]) if b-a>=minimum]


def whole_foot_segments(contact,yaw,max_turn=np.deg2rad(20)):
    """Turning releases a stance until a new observed contact starts."""
    runs=[]
    for start,stop in _segments(contact):
        end=stop
        for row in range(start+1,stop):
            if abs(yaw[row]-yaw[start])>max_turn:
                end=row
                break
        if end-start>=3:runs.append((start,end))
    return runs


def contact_evidence(delta,root,reference,times,probability,keypoints,static_camera):
    points=foot_points(delta,root,reference)
    height=float(np.linalg.norm(reference[5]-reference[0])+np.mean([np.linalg.norm(reference[k]-reference[k+1])+np.linalg.norm(reference[k+1]-reference[k+2]) for k in (14,18)]))
    if len(times)<3:
        return {'floor_m':None,'static':np.zeros((len(times),2,2),bool),'points':points,
                'image_still':np.zeros((len(times),2),bool),'height_m':height,'segments':[]}
    speed=np.linalg.norm(np.gradient(points,times,axis=0),axis=-1)
    image_speed=np.linalg.norm(np.gradient(keypoints[:,[15,16],:2],times,axis=0),axis=-1)
    body_px=np.maximum(np.linalg.norm(keypoints[:,[15,16],:2].mean(axis=1)-keypoints[:,[5,6],:2].mean(axis=1),axis=-1),50)
    image_still=(image_speed<np.maximum(body_px[:,None]*.13,18))&(keypoints[:,[15,16],2]>.5)
    if not static_camera:
        image_still[:]=False
    probability=probability.reshape(len(times),2,2)
    quiet=(speed<height*.18)&(probability>.55)
    observed=quiet&(image_still[:,:,None] if static_camera else probability>.85)
    candidates=points[...,2][observed]
    if len(candidates)<6:
        return {'floor_m':None,'static':np.zeros_like(observed),'points':points,
                'image_still':image_still,'height_m':height,'segments':[]}
    floor=float(np.percentile(candidates,15))
    low=points[...,2]<floor+height*.035
    contact=observed&low
    # Remove isolated confidence spikes. Every retained tag has a temporal run.
    for side in range(2):
        for marker in range(2):
            valid=np.zeros(len(times),bool)
            for start,stop in _segments(contact[:,side,marker]):valid[start:stop]=True
            contact[:,side,marker]=valid
    return {'floor_m':floor,'static':contact,'points':points,'image_still':image_still,
            'height_m':height,'segments':[(side,marker,a,b) for side in range(2) for marker in range(2)
                                        for a,b in _segments(contact[:,side,marker])]}


def _solve_leg(delta,root,reference,side,goal):
    thigh,shin,foot=(14,15,16) if side==0 else (18,19,20)
    positions=canonical_fk(delta[None],root[None],reference)[0]
    hip,knee,ankle=positions[[thigh,shin,foot]]
    if np.linalg.norm(goal-ankle)<1e-7:return True
    length_a=float(np.linalg.norm(knee-hip));length_b=float(np.linalg.norm(ankle-knee))
    vector=goal-hip;distance=float(np.linalg.norm(vector))
    if distance<1e-8:return False
    direction=vector/distance
    bounded=float(np.clip(distance,abs(length_a-length_b)+1e-8,length_a+length_b-1e-8))
    bend=knee-hip-direction*np.dot(knee-hip,direction)
    if np.linalg.norm(bend)<1e-7:
        bend=delta[thigh]@np.array([0.,-1.,0.]);bend-=direction*np.dot(bend,direction)
    bend/=max(np.linalg.norm(bend),1e-8)
    along=(length_a**2-length_b**2+bounded**2)/(2*bounded)
    next_knee=hip+direction*along+bend*np.sqrt(max(0,length_a**2-along**2))
    next_ankle=hip+direction*bounded
    delta[thigh]=rotation_between(knee-hip,next_knee-hip)@delta[thigh]
    delta[shin]=rotation_between(ankle-knee,next_ankle-next_knee)@delta[shin]
    return abs(bounded-distance)<1e-5


def process_contacts(delta,root,reference,times,probability,keypoints,static_camera=True):
    """Correct observed contacts; free-foot clearance affects only that leg."""
    delta=delta.copy();root=root.copy()
    evidence=contact_evidence(delta,root,reference,times,probability,keypoints,static_camera)
    floor=evidence['floor_m'];report={'method':'observed_contact_v2','floor_m':floor,
        'floor_evidence':'model static probability + low/slow proxies + image ankles' if static_camera else 'model probability + low/slow proxies; moving-camera image evidence disabled',
        'marker_definition':'estimated heel/forefoot proxies, not measured sole points',
        'tilt_bias_deg':[0.,0.],'whole_foot_segments':0,'pivot_segments':0,'reach_limited':0,
        'free_foot_lifts':0,'heading_release_degrees':20,'root_floor_shift_m':0.}
    if floor is None:return delta,root,evidence,report
    # A stable bias may be removed only when both points and the image are still.
    for side,foot in enumerate((16,20)):
        mask=np.all(evidence['static'][:,side],axis=1)
        if np.count_nonzero(mask)>=6:
            corrections=[]
            for matrix in delta[mask,foot]:
                up=matrix[:,2]
                flatten=rotation_between(up,np.array([0.,0.,1.]))
                corrections.append(matrix.T@flatten@matrix)
            correction=Rotation.from_matrix(np.array(corrections)).mean()
            degrees=float(np.rad2deg(correction.magnitude()))
            if degrees<=25:
                delta[:,foot]=delta[:,foot]@correction.as_matrix()
                report['tilt_bias_deg'][side]=degrees
    evidence=contact_evidence(delta,root,reference,times,probability,keypoints,static_camera)
    floor=evidence['floor_m']
    if floor is None:return delta,root,evidence,report
    report['floor_m']=floor
    contact=evidence['static']
    constraints={}
    for side,foot in enumerate((16,20)):
        offsets=foot_offsets(reference,side)
        forward=np.einsum('tij,j->ti',delta[:,foot],np.array([0.,-1.,0.]))
        yaw=np.unwrap(np.arctan2(forward[:,0],-forward[:,1]))
        whole=contact[:,side].all(axis=1)
        runs=[]
        for start,stop in whole_foot_segments(whole,yaw):
            runs.append((start,stop,True,0))
        occupied=np.zeros(len(times),bool)
        for start,stop,_,_ in runs:occupied[start:stop]=True
        for marker in (0,1):
            for start,stop in _segments(contact[:,side,marker]&~occupied&~contact[:,side,1-marker]):
                runs.append((start,stop,False,marker))
        for start,stop,flat,marker in runs:
            anchor=evidence['points'][start,side,marker].copy();anchor[2]=floor
            heading=float(yaw[start])
            target_rotation=Rotation.from_euler('z',heading).as_matrix() if flat else None
            report['whole_foot_segments' if flat else 'pivot_segments']+=1
            for row in range(start,stop):
                fade=min((times[row]-times[start])/.10,(times[stop-1]-times[row])/.10,1.)
                fade=max(0.,fade);weight=fade*fade*(3-2*fade)
                if weight>0:constraints.setdefault(row,[]).append((side,foot,marker,anchor,target_rotation,weight,offsets))
    for row in range(len(times)):
        for side,foot,marker,anchor,target_rotation,weight,offsets in constraints.get(row,[]):
            old=delta[row,foot]
            if target_rotation is not None:
                difference=Rotation.from_matrix(target_rotation@old.T).as_rotvec()
                delta[row,foot]=Rotation.from_rotvec(difference*weight).as_matrix()@old
            positions=canonical_fk(delta[row:row+1],root[row:row+1],reference)[0]
            desired=anchor-delta[row,foot]@offsets[marker]
            goal=positions[foot]*(1-weight)+desired*weight
            report['reach_limited']+=int(not _solve_leg(delta[row],root[row],reference,side,goal))
        for side,foot in enumerate((16,20)):
            current=foot_points(delta[row:row+1],root[row:row+1],reference)[0,side]
            penetration=floor-float(current[:,2].min())
            if penetration>.001 and not contact[row,side].any():
                positions=canonical_fk(delta[row:row+1],root[row:row+1],reference)[0]
                goal=positions[foot]+[0,0,min(penetration,evidence['height_m']*.08)]
                report['reach_limited']+=int(not _solve_leg(delta[row],root[row],reference,side,goal))
                report['free_foot_lifts']+=1
    return delta,root,evidence,report


def _quaternions(matrices):
    shape=matrices.shape[:-2]
    q=Rotation.from_matrix(matrices.reshape(-1,3,3)).as_quat()[:,[3,0,1,2]].reshape(*shape,4)
    for row in range(1,len(q)):
        q[row]*=np.where(np.sum(q[row]*q[row-1],axis=-1,keepdims=True)<0,-1,1)
    return q.astype(np.float32)


def attach_fingers(metadata,arrays,finger_data):
    """Attach wrist-relative swing observations in Motion v1's canonical basis.

    Long gaps relax through short inferred transitions, leaving the unknown
    middle invalid. The Blender adapter inherits the animated parent there;
    an identity *world* pose is never substituted for missing observations.
    """
    count=len(arrays['timestamps_s'])
    values=np.asarray(finger_data['finger_relative_quat'],dtype=np.float64)
    if values.shape!=(count,30,4) or not np.isfinite(values).all():
        raise ValueError('Expected frame-aligned wrist-relative finger quaternions')
    valid=np.asarray(finger_data['rotation_valid'],dtype=bool)
    observed=np.asarray(finger_data['observed'],dtype=bool)
    confidence_valid=np.asarray(finger_data['confidence_valid'],dtype=bool)
    confidence=np.asarray(finger_data['confidence'],dtype=np.float32)
    if any(value.shape!=(count,30) for value in (valid,observed,confidence_valid,confidence)):
        raise ValueError('Finger mask shape disagrees with body frames')
    if np.any(observed&~valid) or np.any(confidence_valid&~observed):
        raise ValueError('Finger observations and confidence masks disagree')
    if not np.isfinite(confidence).all() or np.any((confidence<0)|(confidence>1)):
        raise ValueError('Finger confidence must be finite in [0,1]')
    source_times=np.asarray(finger_data['timestamps_s'],dtype=float)
    if source_times.shape!=(count,) or not np.allclose(source_times,arrays['timestamps_s'],atol=1e-7,rtol=0):
        raise ValueError('Finger and body timestamps disagree')
    norms=np.linalg.norm(values,axis=-1)
    if np.any(norms<1e-8):raise ValueError('Degenerate finger quaternion')
    values/=norms[...,None]
    values,valid,finger_stability=motion_fingers.stabilize(values,valid,source_times)
    finger_rotation=Rotation.from_quat(values[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(count,30,3,3)
    wrist=arrays['delta_world_quat'][:,[9,13]][:,:,[1,2,3,0]]
    wrist=Rotation.from_quat(wrist.reshape(-1,4)).as_matrix().reshape(count,2,3,3)
    world=np.concatenate([wrist[:,side,None]@finger_rotation[:,side*15:(side+1)*15] for side in range(2)],axis=1)
    quats=_quaternions(world)
    quats[~valid]=[1,0,0,0]
    arrays['delta_world_quat'][:,22:]=quats
    arrays['rotation_valid'][:,22:]=valid
    arrays['reference_valid'][22:]=True
    arrays['confidence'][:,22:]=np.where(confidence_valid,confidence,0)
    arrays['confidence_valid'][:,22:]=confidence_valid
    for side,hand in enumerate((9,13)):
        sign=1 if side==0 else -1
        for finger in range(5):
            start=22+side*15+finger*3
            for segment,distance in enumerate((.045,.075,.10)):
                arrays['reference_positions_m'][start+segment]=arrays['reference_positions_m'][hand]+[sign*distance,(finger-2)*.018,0]
                arrays['reference_world_quat'][start+segment]=arrays['reference_world_quat'][hand]
    for index in range(22,52):
        parent=motion_asset.PARENTS[index]
        parent_q=arrays['delta_world_quat'][:,parent][:,[1,2,3,0]]
        matrix=Rotation.from_quat(parent_q).as_matrix()
        arrays['joints_world_m'][:,index]=arrays['joints_world_m'][:,parent]+np.einsum('tij,j->ti',matrix,
            arrays['reference_positions_m'][index]-arrays['reference_positions_m'][parent])
    metadata['processing']['finger_completion_policy']='short_gap_then_relaxed'
    metadata['processing']['fingers']={'source':finger_data.get('metadata',{}),
        'observed_channel_frames':int(observed.sum()),'interpolated_channel_frames':int((valid&~observed).sum()),
        'missing_channel_frames':int((~valid).sum()),'representation':'wrist-relative swing; axial twist unobserved',
        'stabilization':finger_stability}
    metadata['coverage']['observed_fingers']=[motion_asset.JOINTS[22+i] for i in range(30) if observed[:,i].any()]
    metadata['coverage']['unavailable_fingers']=[motion_asset.JOINTS[22+i] for i in range(30) if not observed[:,i].any()]
    metadata['reference_hash']=motion_asset.reference_hash(arrays)
    motion_asset.validate_asset(metadata,arrays)


def from_cache(cache_path,skeleton_data,model_path,*,provenance=None,foot_lock=True,static_camera=True,static_pose=False):
    """Return metadata, arrays and review evidence; no source files are changed."""
    try:
        from .motion_asset_video import _template,BODY_SUFFIXES
    except ImportError:
        from motion_asset_video import _template,BODY_SUFFIXES
    data=read_cache(cache_path)
    world,camera=data['smpl_params_global'],data['smpl_params_incam']
    frames=len(world['body_pose'])
    if len(skeleton_data['timestamps'])!=frames:raise ValueError('Body cache and skeleton timing disagree')
    if static_pose:
        center=frames//2
        for parameters in (world,camera):
            for name in parameters:parameters[name]=parameters[name][center:center+1].copy()
        for name in ('K_fullimg','kp2d','static_probability'):data[name]=data[name][center:center+1].copy()
        skeleton_data=dict(skeleton_data,joints=skeleton_data['joints'][center:center+1],timestamps=np.array([0.]))
        frames=1
    rest,floor_reference=model_reference(model_path,world['betas'])
    rotations,positions=compose_body(world,rest)
    cam_rot,cam_pos=compose_body(camera,rest)
    reference_rig,template=_template(skeleton_data['joints'])
    reference=np.zeros((52,3),np.float32)
    for j,name in enumerate(BODY_SUFFIXES):reference[j]=MODEL_TO_CANONICAL@reference_rig.bones['mixamorig:'+name].rest_world[:3,3]
    delta=WORLD_TO_CANONICAL@rotations[:,BODY_MAP]@MODEL_TO_CANONICAL.T
    # Align limb pose directions only. Torso, neck, head and collars retain the
    # estimator's rotations; proportion differences are never treated as pose.
    for parent,child in ((7,8),(8,9),(11,12),(12,13),(14,15),(15,16),(18,19),(19,20)):
        source=rest[BODY_MAP[child]]-rest[BODY_MAP[parent]]
        target=MODEL_TO_CANONICAL.T@(reference[child]-reference[parent])
        align=rotation_between(target,source)
        delta[:,parent]=WORLD_TO_CANONICAL@rotations[:,BODY_MAP[parent]]@align@MODEL_TO_CANONICAL.T
    uncalibrated_delta=delta.copy()
    source_points=skeleton_data['joints'][:,BODY_MAP]@WORLD_TO_CANONICAL.T
    source_confidence=np.zeros((frames,22))
    for semantic,coco in ((7,5),(8,7),(9,9),(11,6),(12,8),(13,10),(14,11),(15,13),(16,15),(18,12),(19,14),(20,16)):
        source_confidence[:,semantic]=data['kp2d'][:,coco,2]
    delta,axis_calibration=align_limb_reference(delta,reference,source_points,source_confidence)
    root=positions[:,0]@WORLD_TO_CANONICAL.T
    camera_to_world=rotations[0,0]@cam_rot[0,0].T
    aligned=(camera['transl']-camera['transl'][0])@camera_to_world.T+world['transl'][0]+rest[0]
    root_difference=aligned-positions[:,0]
    root_report={'fixed_camera':bool(static_camera),'camera_vs_global_max_m':float(np.abs(root_difference).max()),
                 'applied_height_change_max_m':0.,'horizontal_policy':'per-contact landing correction','already_camera_derived':bool(np.abs(root_difference).max()<1e-5)}
    times=np.asarray(skeleton_data['timestamps'],dtype=np.float64).copy();times-=times[0]
    if static_camera:
        corrected=root.copy();corrected[:,2]=(aligned@WORLD_TO_CANONICAL.T)[:,2]
        root_report['applied_height_change_max_m']=float(np.abs(corrected[:,2]-root[:,2]).max())
        root=corrected
    raw_delta,raw_root=delta.copy(),root.copy()
    evidence=contact_evidence(delta,root,reference,times,data['static_probability'],data['kp2d'],static_camera)
    if static_camera and not root_report['already_camera_derived']:
        correction=(aligned@WORLD_TO_CANONICAL.T)-root
        landing=sorted({a for _,_,a,_ in evidence['segments']})
        if landing:
            anchors=np.array([correction[i,:2] for i in landing])
            # A landing sets a correction for the next stance; interpolate only
            # where neither foot has observed contact, keeping planted periods fixed.
            values=np.zeros((frames,2));last=np.zeros(2)
            for index,row in enumerate(landing):
                stop=landing[index+1] if index+1<len(landing) else frames
                values[row:stop]=anchors[index];last=anchors[index]
            values[:landing[0]]=values[landing[0]]
            free=~evidence['static'].any(axis=(1,2))
            for a,b in _segments(free,1):
                lo=max(0,a-1);hi=min(frames-1,b)
                u=np.linspace(0,1,hi-lo+1);u=u*u*(3-2*u)
                values[lo:hi+1]=values[lo]*(1-u[:,None])+values[hi]*u[:,None]
            root[:,:2]+=values
        root_report['horizontal_applied_max_m']=float(np.abs(root[:,:2]-raw_root[:,:2]).max())
    contact_report={'method':'disabled'}
    if foot_lock:
        delta,root,evidence,contact_report=process_contacts(delta,root,reference,times,data['static_probability'],data['kp2d'],static_camera)
    quats=np.zeros((frames,52,4),np.float32);quats[...,0]=1;quats[:,:22]=_quaternions(delta)
    valid=np.zeros((frames,52),bool);valid[:,:22]=True
    ref_quats=np.zeros((52,4),np.float32);ref_quats[:,0]=1
    ref_quats[:22]=Rotation.from_matrix(MODEL_TO_CANONICAL).as_quat()[[3,0,1,2]]
    confidence=np.zeros((frames,52),np.float32)
    conf_valid=np.zeros((frames,52),bool)
    for semantic,coco in ((7,5),(8,7),(9,9),(11,6),(12,8),(13,10),(14,11),(15,13),(16,15),(18,12),(19,14),(20,16)):
        confidence[:,semantic]=np.clip(data['kp2d'][:,coco,2],0,1);conf_valid[:,semantic]=True
    points=np.zeros((frames,52,3),np.float32);points[:,:22]=canonical_fk(delta,root,reference)
    contacts=np.full((frames,4),-1,np.int8)
    contacts[:]=evidence['static'].reshape(frames,4).astype(np.int8) if evidence['floor_m'] is not None else -1
    arrays={'timestamps_s':times,'delta_world_quat':quats,'rotation_valid':valid,'root_position_m':root.astype(np.float32),
            'root_valid':np.ones(frames,bool),'reference_positions_m':reference,'reference_world_quat':ref_quats,
            'reference_valid':valid[0].copy(),'confidence':confidence,'confidence_valid':conf_valid,
            'foot_contacts':contacts,'foot_anchors_m':np.zeros((frames,4,3),np.float32),
            'foot_anchor_valid':np.zeros((frames,4),bool),'joints_world_m':points}
    for side,marker,start,stop in evidence['segments']:
        channel=side*2+marker
        anchor=evidence['points'][start,side,marker].copy();anchor[2]=evidence['floor_m']
        arrays['foot_anchors_m'][start:stop,channel]=anchor
        arrays['foot_anchor_valid'][start:stop,channel]=True
    fps=Fraction(float(skeleton_data['fps'])).limit_denominator(1000000)
    uniform=frames>1 and np.allclose(np.diff(times),1/float(fps),rtol=1e-7,atol=1e-10)
    metadata=motion_asset.make_metadata(arrays,
        source={'type':'gvhmr_smplx_rotations','sha256':data['source_sha256'],'path':str(Path(cache_path).resolve()),'importer':'cached tensor parameters'},
        producer={'adapter':'motion_smplx','version':VERSION,'model_sha256':file_hash(model_path),'template':template,'inference_provenance':provenance or {}},
        source_to_canonical={'rotation_wxyz':Rotation.from_matrix(WORLD_TO_CANONICAL).as_quat()[[3,0,1,2]].tolist()},
        timing={'sampling':'single' if frames==1 else ('uniform' if uniform else 'variable'),'fps_num':fps.numerator if uniform else None,'fps_den':fps.denominator if uniform else None,'source_start_s':0},
        processing={'smoothing':False,'root_trajectory':root_report,'foot_lock':contact_report['method'],
                    'static_pose':bool(static_pose),'static_pose_policy':'one center frame' if static_pose else None,
                    'contacts':contact_report,'rest_alignment':'limbs only; no torso/neck/head/collar proportional alignment',
                    'limb_axis_calibration':axis_calibration,
                    'reference_world_root_yaw_deg':180,'resampling':'C1 Hermite quaternion spline'},
        coverage={'observed_rotations':list(motion_asset.JOINTS[:22]),'rotation_source':'SMPL-X estimator local axis angles composed through hierarchy; model estimates, not measured truth',
                  'unavailable_fingers':list(motion_asset.JOINTS[22:]),'confidence':'2D detector confidence on matching joint proxies; not a calibrated rotation confidence',
                  'foot_contacts':'image-supported model estimates; heel/forefoot are virtual proxies'})
    motion_asset.validate_asset(metadata,arrays)
    camera_rotation=cam_rot[:,0]@np.transpose(rotations[:,0],(0,2,1))
    camera_translation=cam_pos[:,0]-np.einsum('tij,tj->ti',camera_rotation,positions[:,0])
    review={'kp2d':data['kp2d'],'intrinsics':data['K_fullimg'],'camera_rotation':camera_rotation,
            'camera_translation':camera_translation,'source_world_joints':positions,
            'source_camera_joints':cam_pos,'source_world_rotations':rotations,
            'raw_canonical_rotations':raw_delta,'raw_canonical_root':raw_root,
            'uncalibrated_canonical_rotations':uncalibrated_delta,
            'processed_rotations':delta,'contact_mask':evidence['static'],'floor_m':evidence['floor_m'],
            'rest_smplx':rest,'static_probability':data['static_probability']}
    return metadata,arrays,review
