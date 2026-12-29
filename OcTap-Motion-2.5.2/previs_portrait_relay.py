"""Reconnect a single face split across two short, overlapping torso tracks."""
from pathlib import Path
import numpy as np


def _portrait(a, b, fps, h):
    # The two nose observations must coincide for several exposures. A close
    # encounter between two distinct faces must never collapse the actors.
    i, j = a['ids'], b['ids']
    n = len(a['body'])
    lo, hi = int(j[0]), int(i[-1])+1
    if (i[0] or j[-1]!=n-1 or not max(3,.10*fps)<=hi-lo<=.55*fps
            or min(n-hi,lo)<.35*fps or not np.array_equal(i,np.arange(hi))
            or not np.array_equal(j,np.arange(lo,n))):
        return
    u,v = a['body'],b['body']
    if np.any((u[:,11:15,2]>.55) | (v[:,11:15,2]>.55)):
        return
    both = (u[:,0,2]>.55) & (v[:,0,2]>.55)
    d = np.linalg.norm(u[:,0,:2]-v[:,0,:2],axis=1)/h
    if (both.sum()<max(3,.1*fps) or np.max(d[both])>.089 or np.median(d[both])>.045
            or not both[hi-1]):
        return
    x = np.concatenate([u[:hi],v[hi:]])
    if np.mean(x[:,0,2]>.6)<.90:
        return
    if np.max(np.linalg.norm(np.diff(x[hi-2:hi+2,0,:2],axis=0),axis=1))>.18*h:
        return
    if __package__:
        from .previs_paired_heads import _crop_target
    else:
        from previs_paired_heads import _crop_target
    # A free foot detection without any hip or knee belongs to the foreground
    # occluder. Exclude it only from the scale fit, never from the raw record.
    x[:,15:17]=0
    target = _crop_target(x,h,fps)
    if target is None or target[0,2]<.24*h:
        return
    return hi,target


def _directions(body,face,fps):
    """Resolve duplicate wrist evidence before relaxing the unseen arm."""
    n=len(face)
    hands=body[:,9:11]
    signal=hands[:,:,2].copy()
    overlap=np.linalg.norm(hands[:,0,:2]-hands[:,1,:2],axis=1)<.19*face[:,2]
    competing=overlap & (signal.min(1)>.15)
    # Strongest contiguous elbow path retains the shared wrist.
    score=signal+.35*body[:,7:9,2]
    for i in np.flatnonzero(competing):
        window=slice(max(0,i-2),i+3)
        signal[i,np.argmin(score[window].mean(0))]=0.
    vectors=np.zeros((n,2,2,3))
    for k,sign in enumerate((1.,-1.)):
        joints=body[:,[5+k,7+k,9+k]]
        good=((signal[:,k]>.51)&(joints[:,0,2]>.32)) | ((joints[:,1,2]>.56)&~competing)
        anchor=np.flatnonzero(good)
        base=np.array([[.29*sign,1.,.12],[.05*sign,1.,.35]])
        vectors[:,k]=base
        if len(anchor)<3:
            continue
        for j in anchor:
            shoulder,elbow,wrist=joints[j]
            span=max(1.,face[j,2])
            if shoulder[2]<.30:
                continue
            a=shoulder[:2]
            c=wrist[:2] if signal[j,k]>.51 else elbow[:2]+[0.,.78*span]
            b=elbow[:2] if elbow[2]>.38 else (a+c)*.5+[.14*sign*span,.28*span]
            for part,v in enumerate((b-a,c-b)):
                if np.linalg.norm(v)>.06*span:
                    vectors[j,k,part]=[*np.clip(v/span,-1.55,1.55),.20 if part==0 else .35]
        # A shoulder-only track provides no evidence for a horizontal T-pose.
        radius=max(1,round(.14*fps))
        valid=np.flatnonzero(~good)
        for i in valid:
            nearest=anchor[np.argmin(abs(anchor-i))]
            strength=max(0.,1-abs(nearest-i)/radius)
            vectors[i,k]+=strength*(vectors[nearest,k]-base)
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(vectors,max(.8,.047*fps),axis=0,mode='nearest')


def arms(rig,rotations,directions,cameras):
    if __package__:
        from . import previs_geometry as geom
        from .previs_returning_crop import _aim
    else:
        import previs_geometry as geom
        from previs_returning_crop import _aim
    if isinstance(rig,str):
        with np.load(Path(__file__).with_name('base-bodies.npz')) as bodies:
            rest=bodies['joints'][int(rig[-1])-1]@geom.MODEL_TO_BODY
    else:
        from . import base_bodies
        rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@geom.MODEL_TO_BODY
    fitted=rotations.copy()
    # Seat the clavicles on their own sides before resolving a shared wrist.
    fitted[:,13:15]=fitted[:,9:10]
    for row,guide,camera in zip(fitted,directions,cameras):
        view=camera[:3,:3]@np.diag([1.,-1.,1.])
        for k,arm in enumerate((16,17)):
            outward=row[9]@(rest[arm]-rest[33-arm])
            outward/=max(1.e-8,np.linalg.norm(outward))
            for j,(child,limit) in enumerate(((arm,.82),(arm+2,-.09))):
                direction=view@guide[k,j]
                direction/=max(1.e-8,np.linalg.norm(direction))
                direction+=outward*max(0.,limit-direction@outward)
                _aim(row,rest,child,child+2,direction,1.)
    return fitted


def recover(shot, subjects, fps, height, out):
    if (len(subjects)!=2 or len(shot['actors'])!=2 or shot.get('contact_groups')
            or shot.get('vehicle_view') or shot.get('held_props') or shot.get('paired_head_framing')
            or shot.get('stage_roles') or shot.get('continuity_fragments')
            or any(len(s['actor'].get('source_person_ids',()))!=1 or
                   any(s['actor'].get(k) for k in ('support','schematic','raw_segments',
                       'continuity_subject','complete_partial','presence','inferred_partner_range'))
                   for s in subjects)):
        return False
    a,b=sorted(subjects,key=lambda s:s['ids'][0])
    result=_portrait(a,b,fps,height)
    if result is None:
        return False
    hi,target=result
    n=len(target)
    first,second=a['actor'],b['actor']
    arrays=[]
    for actor in (first,second):
        with np.load(actor['data'],allow_pickle=False) as src:
            if set(src.files) != {'world_rotations','block_rotations','indices','root_positions'}:
                return False
            arrays.append(dict(src))
    with np.load(shot['camera'],allow_pickle=False) as cam:
        cameras=cam['camera_to_world']
        f=cam['intrinsics'][0,0]
    if len(cameras)!=n or not np.isfinite(f) or f<=0:
        return False
    scales=[]
    for pose in arrays:
        C=cameras[pose['indices']]
        depth=-np.einsum('ij,ij->i',pose['root_positions']-C[:,:3,3],C[:,:3,2])
        scales.append(np.median(depth)*target[0,2]/f)
    if not (.075<scales[0]<.41 and scales[1]>max(.65,scales[0]*3)):
        return False
    from scipy.spatial.transform import Rotation
    left,right=arrays
    joints=np.concatenate([a['body'][:hi],b['body'][hi:]])
    pose=dict(indices=np.arange(n,dtype=left['indices'].dtype),portrait_framing=target,
              portrait_arms=_directions(joints,target,fps))
    # Preserve the recovered torso's measured articulation. Ease the short
    # transition between solutions on SO(3) rather than blending matrix entries.
    offset=hi-int(b['ids'][0])
    for key in ('world_rotations','block_rotations'):
        sequence=np.concatenate([left[key],right[key][offset:]])
        ramp=min(n-hi,max(3,round(.20*fps)))
        base=sequence[hi-1]
        rel=sequence[hi:hi+ramp] @ base.transpose(0,2,1)
        delta=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(ramp,-1,3)
        u=(np.arange(ramp)+1)/ramp
        step=Rotation.from_rotvec((delta*(u*u*(3-2*u))[:,None,None]).reshape(-1,3))
        sequence[hi:hi+ramp]=step.as_matrix().reshape(rel.shape) @ base
        pose[key]=sequence
    if first.get('kind') in ('BASE_1','BASE_2'):
        pose['world_rotations']=arms(first['kind'],pose['world_rotations'],pose['portrait_arms'],cameras)
    # Carry the measured camera-space depth into the new fragment. The final
    # projection uses the exact head dimensions of the rig during assembly.
    r=left['root_positions']
    eye=cameras[:hi,:3,3]
    depth=-np.einsum('ij,ij->i',r-eye,cameras[:hi,:3,2])
    last=float(np.median(depth[-min(hi,5):]))
    if not np.isfinite(last) or last<=0:
        return False
    tail=cameras[hi:,:3,3]-cameras[hi:,:3,2]*last
    anchor=r[-1]-(eye[-1]-cameras[hi-1,:3,2]*last)
    delta=(target[hi:,:2]-target[hi-1,:2])*(last/f)
    tail+=anchor+delta[:,:1]*cameras[hi:,:3,0]-delta[:,1:]*cameras[hi:,:3,1]
    pose['root_positions']=np.concatenate([r,tail]).astype(r.dtype)
    path=Path(out)/'portrait-relay.npz'
    np.savez_compressed(path,**pose)
    merged=dict(first,data=str(path),continuity_source=first['data'],portrait_relay=True,
                source_person_ids=sorted(set(first['source_person_ids']+second['source_person_ids'])),
                continuity_segments=[dict(first=0,end=hi,source=0),dict(first=hi,end=n,source=1)])
    merged.pop('joint_visibility',None)
    if first.get('joint_visibility') and second.get('joint_visibility'):
        with np.load(first['joint_visibility']) as s,np.load(second['joint_visibility']) as t:
            if (np.array_equal(s['indices'],np.arange(n)) and np.array_equal(t['indices'],np.arange(n))
                    and s['joint_visibility'].shape==t['joint_visibility'].shape==(n,17)):
                v=Path(out)/'portrait-relay-visibility.npz'
                np.savez_compressed(v,indices=s['indices'],joint_visibility=np.concatenate(
                    [s['joint_visibility'][:hi],t['joint_visibility'][hi:]]))
                merged['joint_visibility']=str(v)
    shot['continuity_fragments']=[dict(first),dict(second)]
    shot['actors']=[merged]
    return True
