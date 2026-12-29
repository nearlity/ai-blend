"""Bounded local contact maintenance on a copy of a shared pair trajectory.

Only geometric estimates: this does not recover hidden contact observations.
Root motion stays untouched. Small chest/neck/head corrections and anchored
wrists are solved locally, without separating the entire embrace.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, binary_closing
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from interaction_feet import fk, align, spans, PARENTS


def bounded_vectors(values, maximum):
    length=np.linalg.norm(values,axis=-1,keepdims=True)
    return values*np.minimum(1.,maximum/np.maximum(length,1e-9))


def envelope(first,end,fps):
    length=end-first; ramp=max(2,round(fps*.25))
    t=np.minimum(1.,np.minimum(np.arange(length)+1,length-np.arange(length))/ramp)
    return t*t*(3-2*t)


def chain_correction(rotations,rest,translation,chain,correction,fps,max_angle=15.):
    """Two-link IK with the original bend plane and end-effector orientation."""
    original=np.asarray(rotations);result=original.copy();joints,world=fk(original,rest,translation)
    upper,middle,end=chain; parent=PARENTS[upper]
    for f,p in np.argwhere(np.linalg.norm(correction,axis=-1)>1e-7):
        h,k,a=joints[f,p,[upper,middle,end]];goal=a+correction[f,p]
        l1=np.linalg.norm(k-h);l2=np.linalg.norm(a-k);axis=goal-h;distance=np.linalg.norm(axis)
        if min(l1,l2,distance)<1e-7:continue
        axis/=distance;reach=np.clip(distance,abs(l1-l2)+1e-6,l1+l2-1e-6)
        bend=k-h-axis*np.dot(k-h,axis)
        if np.linalg.norm(bend)<1e-7:continue
        bend/=np.linalg.norm(bend);along=(l1*l1+reach*reach-l2*l2)/(2*reach)
        nk=h+axis*along+bend*np.sqrt(max(0,l1*l1-along*along));na=h+axis*reach
        up=align(k-h,nk-h)@world[f,p,upper];mid=align(a-k,na-nk)@world[f,p,middle]
        result[f,p,list(chain)]=[world[f,p,parent].T@up,up.T@mid,mid.T@world[f,p,end]]
    delta=Rotation.from_matrix((result[:,:,list(chain)]@original[:,:,list(chain)].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(len(original),2,3,3)
    delta=gaussian_filter1d(delta,max(.5,fps*.045),axis=0,mode='nearest')
    # Scale a whole chain together to avoid generating a new bend discontinuity.
    largest=np.linalg.norm(delta,axis=-1).max(-1,keepdims=True)[...,None]
    delta*=np.minimum(1.,np.radians(max_angle)/np.maximum(largest,1e-9))
    result[:,:,list(chain)]=Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(len(original),2,3,3,3)@original[:,:,list(chain)]
    return result


def refine(rotations,translation,rest,vertices,weights,fps,geometry=None,faces=None):
    original=np.asarray(rotations);output=original.copy();n=len(output)
    if original.shape != (n,2,24,3,3) or np.shape(translation)!=(n,2,3) or np.shape(rest)!=(2,24,3):
        raise ValueError('Expected two complete 24-joint contact trajectories')
    if not np.isfinite(fps) or fps<=0 or not all(np.isfinite(x).all() for x in (original,translation,rest,vertices,weights)):
        raise ValueError('Invalid contact trajectory')
    if n<8:return output,dict(applied=False,reason='too short')
    head_ids=np.flatnonzero(weights[:,15]>.8)
    torso_ids=np.flatnonzero(weights[:,[3,6,9,13,14,16,17]].sum(-1)>.75)
    if min(len(head_ids),len(torso_ids))<8:return output,dict(applied=False,reason='missing contact geometry')
    joints,world=fk(original,rest,translation)
    # Stable head-center axis avoids swapping to a different nearby triangle
    # each frame. The support extent is a conservative head-clearance proxy.
    heads=vertices[:,:,head_ids];centers=heads.mean(-2)
    # Keep the side of an embrace stable even when the inferred head centers
    # cross. Separating along that crossed vector can push a head deeper into
    # the other person's face; lateral clearance lets the heads pass alongside.
    pair_axis=translation[:,0]-translation[:,1];pair_axis[:,1]=0
    axis=np.stack([-pair_axis[:,2],np.zeros(n),pair_axis[:,0]],axis=-1)
    if np.median(np.sum(axis*(centers[:,0]-centers[:,1]),axis=-1))<0:axis=-axis
    axis=gaussian_filter1d(axis,max(1.,fps*.15),axis=0,mode='nearest')
    axis/=np.maximum(np.linalg.norm(axis,axis=-1,keepdims=True),1e-8)
    a=np.einsum('nvc,nc->nv',heads[:,0],axis);b=np.einsum('nvc,nc->nv',heads[:,1],axis)
    gap=np.percentile(a,3,axis=-1)-np.percentile(b,97,axis=-1)
    vertical_overlap=np.minimum(heads[:,0,:,1].max(-1),heads[:,1,:,1].max(-1))-np.maximum(heads[:,0,:,1].min(-1),heads[:,1,:,1].min(-1))
    head_distance=np.linalg.norm(centers[:,0]-centers[:,1],axis=-1)
    proximity=np.clip((.30-head_distance)/.10,0,1)
    amount=np.clip((.008-gap)*.5,0,.12)*(vertical_overlap>.04)*proximity
    amount=gaussian_filter1d(amount,max(1.,fps*.13),mode='nearest')
    desired=centers+axis[:,None]*amount[:,None,None]*np.array([1.,-1.])[None,:,None]
    moved=centers.copy();limits={9:8.,12:20.,15:10.};angles={}
    # Distribute clearance over a small chest lean and neck/head adjustment.
    # Root, waist and lower spine remain untouched; bone lengths never change.
    for joint,limit in limits.items():
        current_joints,current_world=fk(output,rest,translation);parent=PARENTS[joint]
        correction=np.zeros((n,2,3))
        for f in range(n):
            for p in range(2):
                h=moved[f,p]-current_joints[f,p,joint]
                if np.linalg.norm(h)<1e-6:continue
                delta=align(h,desired[f,p]-current_joints[f,p,joint])
                local=current_world[f,p,parent].T@delta@current_world[f,p,parent]
                correction[f,p]=Rotation.from_matrix(local).as_rotvec()
        correction=bounded_vectors(gaussian_filter1d(correction,max(.5,fps*.08),axis=0,mode='nearest'),np.radians(limit))
        matrix=Rotation.from_rotvec(correction.reshape(-1,3)).as_matrix().reshape(n,2,3,3)
        output[:,:,joint]=matrix@output[:,:,joint]
        world_delta=current_world[:,:,parent]@matrix@current_world[:,:,parent].swapaxes(-1,-2)
        moved=current_joints[:,:,joint]+np.einsum('npij,npj->npi',world_delta,moved-current_joints[:,:,joint])
        angles[joint]=float(np.degrees(np.linalg.norm(correction,axis=-1).max()))
    report=dict(applied=True,estimated_contacts=True,root_unchanged=True,
        maximum_chest_degrees=angles[9],maximum_neck_degrees=angles[12],maximum_head_degrees=angles[15],wrists=[])
    if geometry is not None and faces is not None:
        # Check the whole opposing mesh: lateral head clearance alone can push
        # the lower person's chin into the taller person's shoulder.
        for iteration in range(5):
            current=geometry(output)+translation[:,:,None]
            correction=np.zeros((n,2,3))
            for f in range(n):
                for p in range(2):
                    other=current[f,1-p];points=current[f,p,head_ids]
                    triangles=other[faces]
                    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
                    normals=np.zeros_like(other)
                    for corner in range(3):np.add.at(normals,faces[:,corner],normal)
                    normals/=np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-9)
                    distance,idx=cKDTree(other).query(points)
                    depth=-np.sum((points-other[idx])*normals[idx],axis=-1)
                    depth=np.where(distance<.12,np.clip(depth-.004,0,.10),0)
                    top=np.argsort(depth)[-12:];total=depth[top].sum()
                    if total>1e-6:
                        direction=np.sum(normals[idx[top]]*depth[top,None],axis=0)
                        length=np.linalg.norm(direction)
                        if length>1e-6:correction[f,p]=direction/length*min(.05,float(depth[top].max()))
            correction=gaussian_filter1d(correction,max(1.,fps*.12),axis=0,mode='nearest')
            centers_now=current[:,:,head_ids].mean(-2);wanted=centers_now+correction
            for joint,limit in ((12,20.),(9,8.),(15,10.)):
                js,ws=fk(output,rest,translation);parent=PARENTS[joint]
                inc=np.zeros((n,2,3))
                for f in range(n):
                    for p in range(2):
                        delta=align(centers_now[f,p]-js[f,p,joint],wanted[f,p]-js[f,p,joint])
                        inc[f,p]=Rotation.from_matrix(ws[f,p,parent].T@delta@ws[f,p,parent]).as_rotvec()
                inc=gaussian_filter1d(inc,max(1.,fps*.10),axis=0,mode='nearest')
                proposed=Rotation.from_rotvec(inc.reshape(-1,3)).as_matrix().reshape(n,2,3,3)@output[:,:,joint]
                total=Rotation.from_matrix((proposed@original[:,:,joint].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(n,2,3)
                total=bounded_vectors(total,np.radians(limit))
                updated=Rotation.from_rotvec(total.reshape(-1,3)).as_matrix().reshape(n,2,3,3)@original[:,:,joint]
                actual=updated@output[:,:,joint].swapaxes(-1,-2)
                world_delta=ws[:,:,parent]@actual@ws[:,:,parent].swapaxes(-1,-2)
                centers_now=js[:,:,joint]+np.einsum('npij,npj->npi',world_delta,centers_now-js[:,:,joint])
                output[:,:,joint]=updated
        vertices=geometry(output)+translation[:,:,None]
        for joint,name in ((9,'chest'),(12,'neck'),(15,'head')):
            report['maximum_'+name+'_degrees']=float(np.degrees(Rotation.from_matrix((output[:,:,joint]@original[:,:,joint].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude().max()))
    joints,world=fk(output,rest,translation)
    # During sustained hand/body proximity, retain a single body-surface
    # location rather than snapping to whichever vertex is nearest each frame.
    for side,(shoulder,elbow,wrist,hand) in enumerate(((16,18,20,22),(17,19,21,23))):
        goals=np.zeros((n,2,3))
        for p in range(2):
            other=1-p;point=joints[:,p,hand]
            distance=[];nearest=[]
            for f in range(n):
                d,ix=cKDTree(vertices[f,other,torso_ids]).query(point[f]);distance.append(d);nearest.append(torso_ids[ix])
            relative=point-joints[:,other,9]
            speed=np.linalg.norm(np.gradient(relative,axis=0)*fps,axis=-1)
            mask=(np.asarray(distance)<.16)&(speed<.35)
            mask=binary_closing(mask,structure=np.ones(max(1,round(fps*.12))))&(np.asarray(distance)<.20)
            for start,end in spans(mask):
                if end-start<max(10,round(fps*.5)):continue
                middle=(start+end)//2;vertex=nearest[middle]
                surface=vertices[start:end,other,vertex]
                offset=point[middle]-vertices[middle,other,vertex]
                # Reduce a large empty hand/body gap, retaining a small soft
                # clearance and the approach side from the observed pose.
                offset=bounded_vectors(offset,.025)
                change=surface+offset-point[start:end]
                change=bounded_vectors(change,.06)*envelope(start,end,fps)[:,None]
                goals[start:end,p]=change
                report['wrists'].append(dict(person=p+1,side=side,first=int(start),end=int(end),vertex=int(vertex)))
        goals=gaussian_filter1d(goals,max(.5,fps*.055),axis=0,mode='nearest')
        output=chain_correction(output,rest,translation,(shoulder,elbow,wrist),goals,fps,15.)
    # Existing foot solver stays independent; more local reach reduces the
    # residual from the preceding root contact displacement without moving hips.
    from interaction_feet import refine as refine_feet
    output,report['feet']=refine_feet(output,translation,rest,fps,max_offset=.10,max_angle=18.)
    # Smooth the correction relative to the source, not the source action.
    # Changing contact normals must not become visible neck or arm jitter.
    corrected=[9,12,15,16,17,18,19,20,21]
    delta=Rotation.from_matrix((output[:,:,corrected]@original[:,:,corrected].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(n,2,len(corrected),3)
    delta=gaussian_filter1d(delta,max(1.,fps*.10),axis=0,mode='nearest')
    output[:,:,corrected]=Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(n,2,len(corrected),3,3)@original[:,:,corrected]
    untouched=[0,3,6,13,14,22,23]
    assert np.array_equal(output[:,:,untouched],original[:,:,untouched])
    return output,report
