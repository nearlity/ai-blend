"""Joint stationary-person constraint for background-confirmed pan shots."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
try:from . import previs_geometry as g,previs_support as support
except ImportError:import previs_geometry as g,previs_support as support

def stabilize(shot,obs,meta,bodies,fps,out):
    quality=json.loads(Path(shot['quality']).read_text('utf8'))
    if not quality.get('pan_reference') or len(shot['actors'])<2:return None
    cam=dict(np.load(shot['camera']));C=cam['camera_to_world'];Ks=cam['intrinsics_frames'];n=len(C);candidates=[]
    for actor in shot['actors']:
        original=Path(actor.get('unrefined_data',actor['data']));name=original.stem
        if not name.startswith('actor-'):continue
        ti=meta['track_ids'].index(name.split('-')[1]);pose=dict(np.load(actor['data']));ix=pose['indices'];kp=obs['kp'][ti,ix]
        good=(kp[:,15:17,2]>.4).all(1);local=pose['world_rotations'];tail=np.flatnonzero(good)[-max(8,round(fps)):]
        if len(tail)<fps*.5:continue
        movement=max(np.median(Rotation.from_matrix(local[tail[0],j].T@local[tail,j]).magnitude()) for j in (1,2,4,5))
        if movement>.3:continue
        root=np.median(pose['root_positions'][tail[-max(4,len(tail)//3):]],axis=0)
        rest=bodies['joints'][0 if actor['kind']=='BASE_1' else 1]@g.MODEL_TO_BODY
        joints=support.joint_positions(local,np.tile(root,(len(ix),1)),rest)
        candidates.append((actor,pose,kp,root,joints,ti))
    if len(candidates)<2:return None
    first=max(int(row[1]['indices'][0]) for row in candidates);new=C.copy();errors=[];fitted_frames=[]
    for f in range(n):
        points=[];xy=[];weights=[]
        for actor,pose,kp,root,joints,ti in candidates:
            found=np.flatnonzero(pose['indices']==f)
            if not len(found):continue
            j=found[0];keep=kp[j,g.COCO,2]>.45
            # Exclude gesturing arms; shoulders, hips and feet constrain scale.
            keep[2:6]=False
            if (kp[j,15:17,2]>.4).sum()<2:keep[8:]=False
            points.extend(joints[j,g.SMPL][keep]);xy.extend(kp[j,g.COCO][keep,:2]);weights.extend(kp[j,g.COCO][keep,2])
            face=kp[j,:5];valid=face[:,2]>.7
            if valid.sum()>=3:
                points.append(joints[j,15]);xy.append(face[valid,:2].mean(0));weights.append(.65)
        if len(points)<3:continue
        points=np.array(points);xy=np.array(xy);weights=np.array(weights);basis=C[f,:3,:3]@np.diag([1.,-1.,-1.])
        def residual(center):return np.r_[((g.project((points-center)@basis,Ks[f])-xy)*weights[:,None]).ravel(),(center-C[f,:3,3])*2]
        fit=least_squares(residual,C[f,:3,3],loss='soft_l1',f_scale=10,max_nfev=40).x
        error=float(np.median(np.linalg.norm(g.project((points-fit)@basis,Ks[f])-xy,axis=1)))
        new[f,:3,3]=fit;errors.append(error);fitted_frames.append(f)
    if not errors or np.median(errors)>40:return None
    for axis in range(3):new[:,axis,3]=np.interp(np.arange(n),fitted_frames,new[fitted_frames,axis,3])
    new[:,:3,3]=gaussian_filter1d(new[:,:3,3],1.2,axis=0,mode='nearest')
    for actor,pose,kp,root,joints,ti in candidates:
        ix=pose['indices'];roots=np.tile(root,(len(ix),1))
        pose['root_positions']=roots;np.savez_compressed(actor['data'],**pose)
    path=Path(out)/'camera.npz';cam['camera_to_world']=new;np.savez_compressed(path,**cam)
    shot['unrefined_camera']=shot['camera'];shot['camera']=str(path)
    return dict(stationary_people=len(candidates),median_projection_error_px=float(np.median(errors)),first=first,camera_translation_only=True)
