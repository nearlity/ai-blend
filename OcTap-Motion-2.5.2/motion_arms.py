"""Whole-sequence SO3 arm stabilization, CPU only.

The constrained variable is a small world-orientation correction. A single
temporal objective balances unchanged poses against angular acceleration,
including boundaries where fast/uncertain observations force zero correction.
Image constraints are solved jointly, not independently clipped after filtering.
"""
from __future__ import annotations
import copy
import time
import numpy as np
from scipy.ndimage import maximum_filter1d,median_filter,gaussian_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

PARENTS=(-1,0,1,2,3,4,3,6,7,8,3,10,11,12,0,14,15,16,0,18,19,20)
SELECTED=(7,8,11,12)
SIDES=((7,8,9,5,7,9),(11,12,13,6,8,10))
CANONICAL_TO_WORLD=np.array([[-1.,0.,0.],[0.,0.,1.],[0.,1.,0.]])

def _matrices(q):
    return Rotation.from_quat(q[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)

def _fk(world,root,reference):
    points=np.empty((len(world),22,3),float);points[:,0]=root
    for child in range(1,22):
        parent=PARENTS[child]
        points[:,child]=points[:,parent]+world[:,parent]@(reference[child]-reference[parent])
    return points

def _project(points,evidence):
    points=points@CANONICAL_TO_WORLD
    camera=np.einsum('tij,tkj->tki',evidence['camera_rotation'],points)+evidence['camera_translation'][:,None]
    image=np.einsum('tij,tkj->tki',evidence['intrinsics'],camera)
    return image[...,:2]/np.maximum(image[...,2:],1e-8)

def _wrap(value):return (value+np.pi)%(2*np.pi)-np.pi

def _angles(world,arrays,evidence,side):
    upper,fore,hand,*_=side
    pixels=_project(_fk(world,arrays['root_position_m'],arrays['reference_positions_m']),evidence)
    vectors=np.stack((pixels[:,fore]-pixels[:,upper],pixels[:,hand]-pixels[:,fore]),axis=1)
    return np.arctan2(vectors[...,1],vectors[...,0])

def _apply(world,delta):
    result=world.copy()
    result[:,SELECTED]=Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(len(world),4,3,3)@world[:,SELECTED]
    return result

def _halfspace(proposal,gradients,bound):
    if np.all(gradients@proposal<=bound+1e-12):return proposal
    candidates=[np.zeros_like(proposal)]
    for gradient in gradients:
        x=proposal-gradient*(gradient@proposal-bound)/max(gradient@gradient,1e-20)
        if np.all(gradients@x<=bound+1e-10):candidates.append(x)
    x=proposal-gradients.T@np.linalg.pinv(gradients@gradients.T)@(gradients@proposal-bound)
    if np.all(gradients@x<=bound+1e-10):candidates.append(x)
    return min(candidates,key=lambda x:np.linalg.norm(x-proposal))

def _motion_weights(kp,times,low,high):
    dt=float(np.median(np.diff(times)));xy=median_filter(kp[...,:2],size=(3,1,1),mode='nearest')
    shoulders=xy[:,[5,6]].mean(axis=1);hips=xy[:,[11,12]].mean(axis=1)
    visible=(kp[:,[5,6,11,12],2]>.5).all(axis=1)
    scale=float(np.median(np.linalg.norm(shoulders[visible]-hips[visible],axis=-1))) if visible.any() else 0.
    if scale<20:return np.zeros((len(times),2))
    relative=gaussian_filter1d(xy[:,[9,10]]-shoulders[:,None],.033/dt,axis=0,mode='nearest')
    speed=np.linalg.norm(np.gradient(relative,times,axis=0),axis=-1)/scale
    speed=maximum_filter1d(speed,size=2*int(round(.067/dt))+1,axis=0,mode='nearest')
    blend=np.clip((speed-low)/(high-low),0,1);weights=1-blend*blend*(3-2*blend)
    weights[(kp[:,[9,10],2]<=.65)|(~(kp[:,[5,6],2]>.65).all(axis=1))[:,None]]=0
    return weights

def _refine(metadata,arrays,evidence=None):
    """Return copied metadata, Motion v1 arrays, and auditable parameters/report."""
    evidence=evidence or {};options=dict(evidence.get('arms_options',{}))
    strength=float(options.get('curvature_strength',1.0))
    tolerance=float(options.get('image_tolerance_deg',.25));margin=float(options.get('linear_margin_deg',.05))
    constrained=bool(options.get('image_constraint',True));gated=bool(options.get('observed_motion_gate',True))
    low=float(options.get('motion_low_torso_s',.35));high=float(options.get('motion_high_torso_s',1.0))
    limit=float(options.get('max_correction_deg',4.));confidence=float(options.get('confidence',.5));min_pixels=float(options.get('min_pixels',20.))
    params=np.array([strength,tolerance,margin,low,high,limit,confidence,min_pixels])
    if not np.isfinite(params).all() or not (strength>=0 and 0<=margin<=tolerance and 0<=low<high and limit>0 and 0<=confidence<=1 and min_pixels>0):raise ValueError('Invalid refinement options')
    times=np.asarray(arrays['timestamps_s'],float);n=len(times)
    if n<3 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Expected increasing timestamps')
    if gated or constrained:
        kp=np.asarray(evidence['kp2d'],float)
        if kp.shape[:2]!=(n,17) or kp.shape[2]!=3 or not np.isfinite(kp).all():raise ValueError('Expected aligned finite 17-joint 2D observations')
    original=np.asarray(arrays['delta_world_quat'][:,:22],float);world=_matrices(original)
    weights=_motion_weights(kp,times,low,high) if gated else np.ones((n,2))
    dt=np.diff(times);h=1/30
    d2=diags([2*h*h/(dt[:-1]*(dt[:-1]+dt[1:])),
              -2*h*h/(dt[:-1]*dt[1:]),2*h*h/(dt[1:]*(dt[:-1]+dt[1:]))],[0,1,2],shape=(n-2,n)).tocsc()
    increment=world[1:,SELECTED]@world[:-1,SELECTED].transpose(0,1,3,2)
    velocity=Rotation.from_matrix(increment.reshape(-1,3,3)).as_rotvec().reshape(n-1,4,3)/dt[:,None,None]
    acceleration=np.diff(velocity,axis=0)/(dt[:-1]+dt[1:])[:,None,None]*2*h*h
    delta=np.zeros((n,4,3));reports=[];rho=10.;started=time.monotonic()
    for side_index,side in enumerate(SIDES):
        slots=[2*side_index,2*side_index+1]
        valid=weights[:,side_index]>0;valid[[0,-1]]=False
        gradients=np.zeros((n,2,6));baseline=None
        if constrained:
            observed=np.stack((kp[:,side[4],:2]-kp[:,side[3],:2],kp[:,side[5],:2]-kp[:,side[4],:2]),axis=1)
            conf=np.stack((np.minimum(kp[:,side[3],2],kp[:,side[4],2]),np.minimum(kp[:,side[4],2],kp[:,side[5],2])),axis=1)
            visible=(conf>confidence)&(np.linalg.norm(observed,axis=-1)>min_pixels);valid&=visible.all(axis=1)
            target=np.arctan2(observed[...,1],observed[...,0]);baseline=_angles(world,arrays,evidence,side);residual=_wrap(baseline-target)
            for axis in range(6):
                test=np.zeros_like(delta);test[:,slots[axis//3],axis%3]=1e-4
                gradients[:,:,axis]=np.sign(residual)*_wrap(_angles(_apply(world,test),arrays,evidence,side)-baseline)/1e-4
        penalties=1/np.maximum(weights[:,side_index],.001)**2
        solve=splu((diags(penalties+rho)+strength*(d2.T@d2)).tocsc())
        forcing=-strength*d2.T@acceleration[:,slots].reshape(n-2,6)
        z=np.zeros((n,6));u=z.copy();primal=dual=0.
        for iteration in range(_MAX_ITERATIONS):
            if time.monotonic()-started>_MAX_SOLVER_SECONDS:
                raise _Unavailable("solver_timeout")
            x=solve.solve(forcing+rho*(z-u));old=z.copy();z=x+u
            for row in np.flatnonzero(valid):
                if constrained:z[row]=_halfspace(z[row],gradients[row],np.deg2rad(tolerance-margin))
                magnitude=np.linalg.norm(z[row].reshape(2,3),axis=1).max()
                z[row]*=min(1,np.deg2rad(limit)/max(magnitude,1e-12))
            z[~valid]=0;u+=x-z
            primal=float(abs(x-z).max());dual=float(rho*abs(z-old).max())
            if primal<1e-8 and dual<1e-8:break
        active_primal=float(abs(x[valid]-z[valid]).max()) if valid.any() else 0.
        if active_primal>1e-7 or primal>1e-4 or dual>1e-7:
            raise _Unavailable("solver_not_converged")
        delta[:,slots]=z.reshape(n,2,3)
        halved=np.zeros(n,int)
        if constrained:
            for _ in range(16):
                after=_angles(_apply(world,delta),arrays,evidence,side)
                bad=valid&np.any(abs(_wrap(after-target))>abs(residual)+np.deg2rad(tolerance),axis=1)
                if not bad.any():break
                delta[bad,slots[0]:slots[-1]+1]*=.5;halved[bad]+=1
            after=_angles(_apply(world,delta),arrays,evidence,side)
            bad=valid&np.any(abs(_wrap(after-target))>abs(residual)+np.deg2rad(tolerance),axis=1)
            delta[bad,slots[0]:slots[-1]+1]=0
        if halved.any():
            raise _Unavailable("nonlinear_constraint_not_converged")
        reports.append({'active_primal_residual':active_primal,'converged':True,'side':('left','right')[side_index],'iterations':iteration+1,'primal_residual':primal,'dual_residual':dual,'active_frames':int(valid.sum()),'backtracked_frames':int((halved>0).sum())})
    new_world=_apply(world,delta);output={name:value.copy() for name,value in arrays.items()}
    q=Rotation.from_matrix(new_world[:,SELECTED].reshape(-1,3,3)).as_quat()[:,[3,0,1,2]].reshape(n,4,4)
    q*=np.where(np.sum(q*original[:,SELECTED],axis=-1,keepdims=True)<0,-1,1)
    output['delta_world_quat'][:,SELECTED]=q.astype(output['delta_world_quat'].dtype)
    for slot,joint in enumerate(SELECTED):
        unchanged=np.linalg.norm(delta[:,slot],axis=-1)<1e-14
        output['delta_world_quat'][unchanged,joint]=arrays['delta_world_quat'][unchanged,joint]
    if 'joints_world_m' in output:
        joints=_fk(new_world,arrays['root_position_m'],arrays['reference_positions_m'])
        for side_index,selected in enumerate(((8,9),(12,13))):
            unchanged=np.linalg.norm(delta[:,side_index*2:side_index*2+2],axis=(1,2))<1e-14
            output['joints_world_m'][:,selected]=joints[:,selected].astype(output['joints_world_m'].dtype)
            for joint in selected:output['joints_world_m'][unchanged,joint]=arrays['joints_world_m'][unchanged,joint]
    report={'algorithm':'joint temporal SO3 acceleration and image-direction constrained correction','experimental':True,
      'curvature_strength':strength,'image_constraint':constrained,'image_tolerance_deg':tolerance,'linear_margin_deg':margin,
      'max_correction_deg':limit,'confidence':confidence,'min_pixels':min_pixels,'observed_motion_gate':gated,
      'motion_low_torso_s':low,'motion_high_torso_s':high,'selected_joints':list(SELECTED),
      'temporal_unit_s':h,'solver':'ADMM; fixed exact zero on fast/uncertain frames; curvature includes boundary neighbors',
      'image_constraints':reports,'max_local_correction_deg':float(np.rad2deg(np.linalg.norm(delta,axis=-1)).max()),
      'unchanged':'root, legs, spine, head, collars, hand orientation, fingers, timing, contacts',
      'limits':'Linearized world angular acceleration objective; 2D estimated direction is not 3D truth; no event/time-window inputs'}
    document=copy.deepcopy(metadata);document.setdefault('processing',{})['experimental_arms_refinement']=copy.deepcopy(report)
    return document,output,report


VERSION = 'arms-stability-v8'
_MAX_ITERATIONS = 240
_MAX_SOLVER_SECONDS = 60.0
_OPTIONS = {
    'curvature_strength': 1.0, 'image_constraint': True,
    'image_tolerance_deg': 0.25, 'linear_margin_deg': 0.05,
    'max_correction_deg': 4.0, 'confidence': 0.5, 'min_pixels': 20.0,
    'observed_motion_gate': True, 'motion_low_torso_s': 0.35,
    'motion_high_torso_s': 1.0,
}


class _Unavailable(RuntimeError):
    pass


def parameters(enabled=True, static_pose=False):
    """Fixed cache configuration; callers choose only whether to enable it."""
    return dict(_OPTIONS, enabled=bool(enabled and not static_pose),
                version=VERSION, selected_joints=list(SELECTED),
                max_iterations=_MAX_ITERATIONS, max_solver_seconds=_MAX_SOLVER_SECONDS)


def _unavailable(arrays, evidence):
    required = ('timestamps_s', 'delta_world_quat', 'root_position_m', 'reference_positions_m')
    if any(key not in arrays for key in required):
        return 'invalid_motion'
    times = np.asarray(arrays['timestamps_s'])
    count = len(times)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        return 'invalid_motion'
    for key, shape in (('delta_world_quat', (count, 52, 4)),
                       ('root_position_m', (count, 3)), ('reference_positions_m', (52, 3))):
        values = np.asarray(arrays[key])
        if values.shape != shape or not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
            return 'invalid_motion'
    if np.any(np.linalg.norm(arrays['delta_world_quat'][:, :22], axis=-1) < 1e-8):
        return 'invalid_motion'
    valid = arrays.get('rotation_valid')
    if valid is not None and (np.shape(valid) != (count, 52) or not np.all(valid[:, :22])):
        return 'unobserved_body_rotations'
    if not isinstance(evidence, dict):
        return 'missing_evidence'
    shapes = {'kp2d': (count, 17, 3), 'camera_rotation': (count, 3, 3),
              'camera_translation': (count, 3), 'intrinsics': (count, 3, 3)}
    for key, shape in shapes.items():
        if key not in evidence:
            return 'missing_evidence'
        value = np.asarray(evidence[key])
        if value.shape != shape or not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            return 'invalid_evidence'
    rotation = evidence['camera_rotation']
    if (np.max(abs(rotation @ np.transpose(rotation, (0, 2, 1)) - np.eye(3))) > 1e-3
            or np.max(abs(np.linalg.det(rotation) - 1)) > 1e-3):
        return 'invalid_evidence'
    intrinsic = evidence['intrinsics']
    if np.any(intrinsic[:, [0, 1, 2], [0, 1, 2]] <= 0):
        return 'invalid_evidence'
    return None


def _update_existing_finger_points(before, after):
    """Retain existing finger local geometry while transporting each wrist."""
    if 'joints_world_m' not in after or after['joints_world_m'].shape[1] < 52:
        return False
    valid = np.asarray(before.get('reference_valid', []), dtype=bool)
    if valid.shape != (52,) or not valid[22:].any():
        return False
    for hand, start in ((9, 22), (13, 37)):
        indices = np.flatnonzero(valid[start:start+15]) + start
        if len(indices):
            displacement = after['joints_world_m'][:, hand] - before['joints_world_m'][:, hand]
            after['joints_world_m'][:, indices] += displacement[:, None]
    return True


def apply(metadata, arrays, evidence, *, enabled=True, static_pose=False):
    """Return metadata, arrays and unchanged evidence without mutating inputs.

    Apply before root-depth stabilization and preferably before attaching new
    fingers. Unavailable/failed refinement returns the original arrays, with a
    reason in processing.arms_stabilization. Caller-owned data is never modified.
    """
    options = parameters(enabled, static_pose)
    document = copy.deepcopy(metadata)
    report = dict(options, status='bypassed')
    document.setdefault('processing', {})['arms_stabilization'] = report
    reason = 'disabled' if not enabled else 'static_pose' if static_pose else None
    if reason is None and len(arrays.get('timestamps_s', [])) < 3:
        reason = 'short_clip'
    if reason is None and metadata.get('source', {}).get('type') != 'gvhmr_smplx_rotations':
        reason = 'unsupported_source'
    if reason is None:
        try:
            reason = _unavailable(arrays, evidence)
        except (TypeError, ValueError, IndexError):
            reason = 'invalid_evidence_or_motion'
    if reason is not None:
        report['reason'] = reason
        return document, arrays, evidence
    started = time.monotonic()
    try:
        _, result, details = _refine(metadata, arrays, dict(evidence, arms_options=dict(_OPTIONS)))
        if not all(np.isfinite(value).all() for value in result.values()):
            raise _Unavailable('nonfinite_result')
        finger_points_updated = _update_existing_finger_points(arrays, result)
    except _Unavailable as exc:
        report.update(reason=str(exc), elapsed_seconds=time.monotonic()-started)
        return document, arrays, evidence
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        report.update(reason='solver_error', error_type=type(exc).__name__, elapsed_seconds=time.monotonic()-started)
        return document, arrays, evidence
    report.update(details)
    report.pop('experimental', None)
    report['max_world_correction_deg'] = report.pop('max_local_correction_deg')
    report.update(status='applied', elapsed_seconds=time.monotonic()-started,
                  existing_finger_points_updated=finger_points_updated)
    return document, result, evidence
