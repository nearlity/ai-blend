"""Fit rigid FK segments to partial detector evidence, with a feasible path through time."""
import math

import numpy as np
from mathutils import Quaternion, Vector


def _project(p, camera, size):
    view, t, focal, centre, perspective = camera
    xyz = p @ view.T + t
    depth = -xyz[:, 2]
    if np.min(depth) <= .001:
        return None, None
    d = depth if perspective else np.ones(len(p))
    xy = xyz[:, :2] / d[:, None] * focal + centre
    derivative = np.zeros((len(p), 2, 3))
    derivative[:, 0, 0] = focal[0] / d
    derivative[:, 1, 1] = focal[1] / d
    if perspective:
        derivative[:, :, 2] = xyz[:, :2] * focal / d[:, None]**2
    return xy, derivative @ view


def camera_parameters(projection, size):
    view = np.array(projection.view)
    f = projection.unit if projection.unit else 1.
    focal = np.array([f/projection.span_x*size[0], -f/projection.span_y*size[1]])
    centre = np.array([-projection.left/projection.span_x*size[0], projection.top/projection.span_y*size[1]])
    return view[:3,:3], view[:3,3], focal, centre, bool(projection.unit)


def _skew(v):
    x,y,z=v
    return np.array([[0,z,-y],[-z,0,x],[y,-x,0]])


def _segments(origin, deltas, weight):
    points=[origin[0]]
    accumulated=Quaternion()
    for difference, segment in zip(deltas, np.diff(origin,axis=0)):
        accumulated = accumulated @ Quaternion().slerp(difference,weight)
        points.append(points[-1]+np.array(accumulated @ Vector(segment)))
    return np.asarray(points)


def _fit(origin, camera, size, observed, valid, leg, tolerance, follow_arm=False):
    # origin includes the fixed collar (arms) or hip (legs), followed by the
    # measured children. All unknowns are turns, so bone lengths stay fixed.
    original, deriv = _project(origin, camera, size)
    if original is None or not valid.any():
        return None
    count=len(origin)-1
    joint_ids=np.arange(1,len(origin))
    old_error=np.linalg.norm(original[1:]-observed,axis=1)
    if not np.any(old_error[valid]>tolerance):
        return None
    # A hidden wrist or planted foot is also an end-effector target. Allow the
    # distal pivot to counter-rotate while an observed elbow/shoulder moves.
    active=np.array([j for j in range(count) if leg or j or valid[0]])
    if not len(active):
        return None
    prior=np.linalg.norm(deriv[-1],axis=1).mean()
    limits=np.radians([46.,65.] if leg else [30.,62.,72.])
    regularization=max(1.,tolerance*.28)
    delta=[Quaternion() for _ in range(count)]
    p=origin.copy()
    for _ in range(8):
        xy,jac=_project(p,camera,size)
        if xy is None:
            return None
        equations=[]
        goals=[]
        for i in joint_ids:
            turn=np.zeros((3,3*len(active)))
            for k, pivot in enumerate(active):
                if pivot < i:turn[:,3*k:3*k+3]=_skew(p[i]-p[pivot])
            if valid[i-1]:
                equations.extend(jac[i] @ turn)
                goals.extend(observed[i-1]-xy[i])
            # Unobserved tips remain on their existing path. Knees may bend to
            # match an image, but the sole must not lift off its support.
            if i==count and not valid[-1]:
                # With a measured elbow and an occluded wrist, let the wrist
                # follow part of its parent's translation. Locking it in world
                # space forces a compensating bend even on a rigid pan.
                target=origin[i]
                strength=3*prior
                if follow_arm and not leg and valid[-2]:
                    target=target+.65*(p[i-1]-origin[i-1])
                    strength=prior
                equations.extend(strength*turn)
                goals.extend(strength*(target-p[i]))
            elif i==count and leg:
                equations.append(4*prior*turn[2])
                goals.append(4*prior*(origin[i,2]-p[i,2]))
            elif not valid[i-1]:
                equations.extend(.65*prior*turn)
                goals.extend(.65*prior*(origin[i]-p[i]))
            else:
                equations.append(.18*prior*(camera[0][2] @ turn))
                goals.append(.18*prior*(camera[0][2] @ (origin[i]-p[i])))
        j=np.asarray(equations)
        gradient=j.T @ np.asarray(goals)
        normal=j.T @ j
        normal.flat[::len(normal)+1]+=regularization**2
        step=np.linalg.solve(normal,gradient).reshape(-1,3)
        if np.max(np.linalg.norm(step,axis=1)) < .0005:break
        # The Jacobian uses world axes. Each stored correction is in the
        # original world basis, with all ancestor turns factored out.
        for pivot,vec in zip(active,step):
            angle=np.linalg.norm(vec)
            if angle<=1.e-7:continue
            incoming=Quaternion()
            for previous in delta[:pivot]:incoming=incoming @ previous
            world=Quaternion(Vector(vec/angle),min(angle,math.radians(12)))
            turn=incoming.inverted() @ world @ incoming @ delta[pivot]
            turn.normalize()
            if turn.angle>limits[pivot]:turn=Quaternion().slerp(turn,limits[pivot]/turn.angle)
            delta[pivot]=turn
        p=_segments(origin,delta,1.)
    return delta


def frame(rig, names, camera, size, observed, valid, measured, raw, leg, tolerance, allowance, follow_arm=False):
    bones=[rig.pose.bones[n] for n in names]
    origin=np.array([tuple(rig.matrix_world @ b.head) for b in bones])
    initial,_=_project(origin,camera,size)
    if initial is None:return None
    observed=observed[1:] if leg else observed
    valid=valid[1:] if leg else valid
    measured=measured[1:] if leg else measured
    raw=raw[1:] if leg else raw
    delta=_fit(origin,camera,size,observed,valid,leg,tolerance,follow_arm)
    if delta is None:return None
    q=[b.rotation_quaternion.copy() for b in bones]
    basis=[(rig.matrix_world @ b.matrix).to_quaternion() for b in bones]
    span=sum((b-a).length for a,b in zip(map(Vector,origin[:-1]),map(Vector,origin[1:])))
    base_error=np.linalg.norm(initial[1:]-observed,axis=1)
    raw_error=np.linalg.norm(raw,axis=1)
    full,_=_project(_segments(origin,delta,1.),camera,size)
    if full is None:return None
    # With a fixed 1/8 step a large close-up gesture cannot start at all:
    # its first available state can already exceed a frame's motion budget.
    distance=np.linalg.norm(full-initial,axis=1).max()
    steps=int(np.clip(np.ceil(distance/(.65*allowance)),8,96))
    weights=np.linspace(0.,1.,steps+1)
    positions=np.broadcast_to(origin[0],(len(weights),3)).copy()
    samples=[positions]
    rotations=np.broadcast_to(np.eye(3),(len(weights),3,3)).copy()
    for turn,segment in zip(delta,np.diff(origin,axis=0)):
        axis,angle=turn.to_axis_angle()
        cross=-_skew(axis)
        phase=(angle*weights)[:,None,None]
        rotation=np.eye(3)+np.sin(phase)*cross+(1-np.cos(phase))*(cross@cross)
        rotations=rotations@rotation
        positions=positions+rotations@segment
        samples.append(positions)
    samples=np.stack(samples,axis=1)
    pixels,_=_project(samples.reshape(-1,3),camera,size)
    if pixels is None:return None
    pixels=pixels.reshape(len(weights),len(origin),2)
    states=[]
    for weight,p,xy in zip(weights,samples,pixels):
        error=np.linalg.norm(xy[1:]-observed,axis=1)
        # Single-frame observations cannot drive a new pose, but a nearby
        # joint correction must still respect those measurements.
        limit=np.maximum(base_error,np.minimum(base_error+.35,raw_error+.85))
        if (np.any(error[measured]>limit[measured]+1.e-5) or
                np.any((base_error[measured]<=tolerance)&(error[measured]>tolerance))):
            continue
        if leg and abs(p[-1,2]-origin[-1,2])>.024:continue
        if not valid[-1]:
            attached=follow_arm and not leg and valid[-2]
            expected=.65*(p[-2]-origin[-2]) if attached else 0.
            if np.linalg.norm(p[-1]-origin[-1]-expected)>max(.015,.045*span):continue
            if attached and np.linalg.norm(p[-1]-origin[-1])>.15*span:continue
        # Track the applied image correction, including hidden endpoints, to
        # avoid a discontinuity when confidence first appears or disappears.
        shift=xy[1:]-initial[1:]
        gain=np.maximum(0.,base_error[valid]-error[valid])
        states.append((shift,float(gain.sum()),weight))
    if len(states)<2 or max(s[1] for s in states)<1.:
        return None
    return (q,basis,delta),states


def local_pose(frame_state,weight):
    original,basis,deltas=frame_state
    turns=[Quaternion().slerp(d,weight) for d in deltas]
    incoming=Quaternion()
    for t in turns:incoming=incoming@t
    # Preserve hand/foot world orientation by cancelling all upstream turns.
    turns.append(incoming.inverted())
    poses=[(q @ (b.inverted() @ t @ b)).normalized() for q,b,t in zip(original,basis,turns)]
    for old,new in zip(original,poses):
        if old.dot(new)<0:new.negate()
    return zip(original,poses)


def select(frames, before, raw, allowance, source=None):
    """Minimum-error FK path subject to both original and current velocity limits."""
    n=len(before)
    zero=(np.zeros(before.shape[1:]),0.,0.)
    layers=[row[1] if row is not None else [zero] for row in frames]
    weights=np.ones(n)
    if source is not None:
        # A noisy measured centre should not dictate a one-frame change.
        # Keep the base animation so genuine fast movements still play.
        bend=np.linalg.norm(source[1:-1]-.5*(source[:-2]+source[2:]),axis=2)
        worst=np.nan_to_num(bend,nan=0.).max(axis=1)
        weights[1:-1]=1./np.maximum(1.,worst/(2.*allowance))
    scores=np.array([s[1] for s in layers[0]])*weights[0]
    parents=[]
    for i in range(1,n):
        a,b=layers[i-1],layers[i]
        step=np.array([s[0] for s in b])[:,None]-np.array([s[0] for s in a])[None,:]
        old=before[i]-before[i-1]
        raw_step=raw[i]-raw[i-1]
        known=np.isfinite(old[:,0])
        ok=np.ones((len(b),len(a)),bool)
        if known.any():
            limit=np.minimum(np.linalg.norm(old[known],axis=1),np.linalg.norm(raw_step[known],axis=1))
            # Native evaluation is checked again after installing the Action.
            # Identity->identity stays feasible even if the first pass is
            # already using almost its full allowed temporal correction.
            limit=np.maximum(np.linalg.norm(old[known],axis=1),limit+.85*allowance)
            speed=np.linalg.norm(old[known]+step[:,:,known],axis=3)
            ok &= np.all(speed<=limit+1.e-5,axis=2)
        if (~known).any():
            ok &= np.all(np.linalg.norm(step[:,:,~known],axis=3) <= max(2.,allowance*1.5),axis=2)
        correction=np.linalg.norm(step,axis=3)
        if source is not None:
            # Apply the motion budget to the change in correction itself. A
            # reversal can preserve speed magnitude while changing direction.
            ok &= np.all(correction <= allowance + 1.e-5, axis=2)
        smooth=correction.mean(axis=2)
        totals=np.where(ok,scores[None,:]-.12*smooth,-np.inf)
        best=totals.argmax(axis=1)
        scores=totals[np.arange(len(b)),best]+weights[i]*np.array([s[1] for s in b])
        parents.append(best)
    path=[int(scores.argmax())]
    for prev in reversed(parents):path.append(int(prev[path[-1]]))
    return list(reversed(path))
