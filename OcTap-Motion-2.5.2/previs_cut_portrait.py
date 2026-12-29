"""Restore a late-starting cropped portrait only with own-face evidence from the cut."""
from pathlib import Path
import pickle
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
try:
    from . import previs_geometry as g,previs_support as support,motion_smplx
except ImportError:
    import previs_geometry as g,previs_support as support,motion_smplx


def prefix_motion(video, first, landmarks, fps):
    import cv2
    cap=cv2.VideoCapture(str(video));frames=[]
    try:
        for _ in range(first+1):
            ok,img=cap.read()
            if not ok:return None
            h,w=img.shape[:2];sc=min(.55,640/w)
            gray=cv2.cvtColor(cv2.resize(img,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            frames.append(gray)
    finally:cap.release()
    points=landmarks[landmarks[:,2]>.33,:2]*sc
    if len(points)<3 or np.ptp(points[:,0]) < .028*w*sc:return None
    rad=max(6,round(.018*w*sc)); seek=round(.045*w*sc); shapes=frames[-1].shape
    traces=[]
    for p in points:
        x,y=np.round(p).astype(int)
        if x-rad<0 or y-rad<0 or x+rad>=shapes[1] or y+rad>=shapes[0]:continue
        target=frames[-1][y-rad:y+rad+1,x-rad:x+rad+1]
        if target.std()<9:continue
        y0=max(0,y-rad-seek);x0=max(0,x-rad-seek);x1=min(shapes[1],x+rad+seek+1);y1=min(shapes[0],y+rad+seek+1)
        trace=[]
        for frame in frames:
            score=cv2.matchTemplate(frame[y0:y1,x0:x1],target,cv2.TM_CCOEFF_NORMED);_,conf,_,loc=cv2.minMaxLoc(score)
            if conf<.73:break
            trace.append((x0+loc[0]+rad-x,y0+loc[1]+rad-y))
        if len(trace)==len(frames):
            traces.append((p,trace))
    if len(traces)<2:return None
    if max(np.linalg.norm(a[0]-b[0]) for a in traces for b in traces)<rad*1.45:return None
    shifts=np.stack([v for _,v in traces]);center=np.median(shifts,axis=0)
    if np.percentile(np.linalg.norm(shifts-center[None],axis=2),95)>rad*.8:return None
    return center/sc

def _fit(rot,root,C,K,rest,face,target):
    basis=C[:3,:3]@np.diag([1.,-1.,-1.])
    camera_pose=basis.T@rot
    p0=(root-C[:3,3])@basis
    if not .35<p0[2]<4:return None
    good=target[:,2]>.30
    if not (good[:5].sum()>=3 and good[5:].all()):return None
    def project(v):
        r=Rotation.from_rotvec(v[3:6]).as_matrix()@camera_pose
        r[15]=Rotation.from_rotvec(v[6:]).as_matrix()@r[15]
        P=support.joint_positions(r[None],np.zeros((1,3)),rest)[0]
        points=np.vstack(((face-rest[15])@r[15].T+P[15],P[[16,17]]))+v[:3]
        return g.project(points,K),r,points
    def loss(v):
        err=(project(v)[0][good]-target[good,:2])*target[good,2,None]
        return np.r_[err.ravel(),v[3:6]*16,v[6:]*10,(v[2]-p0[2])*18]
    initial=np.r_[p0,np.zeros(6)]
    v=least_squares(loss,initial,loss='soft_l1',f_scale=7,max_nfev=55,
                    bounds=(np.r_[[-np.inf,-np.inf,.32],np.full(6,-.8)],np.r_[[np.inf,np.inf,4.5],np.full(6,.8)])).x
    uv,r,points=project(v)
    before=float(np.median(np.linalg.norm(project(initial)[0][good]-target[good,:2],axis=1)))
    error=float(np.median(np.linalg.norm(uv[good]-target[good,:2],axis=1)))
    if error>before*.78 or error>np.ptp(target[:5,0])*.20 or points[:,2].min()<.22:return None
    return error,v[:3],r,camera_pose,np.median(points[:5,2])

def restore(archive,actor,track,folder,boxes,C,K,fps,size,detector_fps):
    visible=actor['presence']['visible_range'];first=visible[0]
    width,height=size
    if not .45*fps<=first<=1.65*fps or visible[1]-first<2*fps or actor.get('raw_segments'):
        return None
    box=boxes[first];extent=box[3]-box[1]
    if (not np.isfinite(box).all() or box[3]<.965*height or extent<.64*height
            or box[2]-box[0]<.34*width or box[0]<.025*width or box[2]>.975*width):
        return None
    ix=archive['indices']
    if (not len(ix) or ix[0]<0 or ix[-1]>=len(C) or not np.all(np.diff(ix)==1)
            or 'world_rotations' not in archive or actor.get('kind') not in ('BASE_1','BASE_2')):
        return None
    run=next((r for r in track['runs'] if abs(r['first']/detector_fps-first/fps)<.08),None)
    if not run or not actor.get('raw') or not Path(actor['raw']).is_file():return None
    try:
        evidence=motion_smplx.read_cache(actor['raw'])['kp2d']
    except (OSError, ValueError, EOFError, KeyError, RuntimeError, pickle.UnpicklingError):
        # Transferred projects may contain only the baked motion. Its
        # existing visibility is authoritative without original observations.
        return None
    if len(evidence)<fps*2:return None
    target=np.median(evidence[:max(5,round(.6*30)),:7],axis=0)
    if np.sum(target[:5,2]>.33)<3 or np.ptp(target[:5,0])<.075*width:return None
    traced=prefix_motion(folder/'input.mp4',first,target[:5],fps)
    if traced is None:return None
    roots=archive['root_positions'];world=archive['world_rotations']
    j=int(actor['kind'][-1])-1
    with np.load(Path(__file__).with_name('base-bodies.npz')) as bodies:
        rest=bodies['joints'][j]@g.MODEL_TO_BODY
        face=bodies['vertices'][j][[332,2800,6260,583,4071]]@g.MODEL_TO_BODY
    candidates=[]
    for fi in np.flatnonzero((ix>=first)&(ix<first+fps*1.35))[::max(2,round(.24*fps))]:
        answer=_fit(world[fi],roots[fi],C[ix[fi]],K[ix[fi]],rest,face,target)
        if answer is not None:candidates.append((answer[0],fi,answer))
    if not candidates:return None
    error,fi,(_,reference,rot,base,face_z)=min(candidates,key=lambda x:x[0])
    indices=np.arange(ix[-1]+1);live=np.clip(np.round((indices/fps-run['first']/detector_fps)*30).astype(int),0,len(evidence)-1)
    obs=evidence[live,:7];face_shift=np.median(obs[:,:5,:2]-target[None,:5,:2],axis=1)
    shift=gaussian_filter1d(median_filter(face_shift,size=(5,1),mode='nearest'),1.2,axis=0,mode='nearest')
    shift[:first]=traced[:first]+shift[first]
    # Keep slow observed portrait movement. Return gradually to raw motion
    # when subject bearing/scale, the torso, or face confidence departs.
    scale=np.linalg.norm(obs[:,0,:2]-obs[:,4,:2],axis=1)/max(1,np.linalg.norm(target[0,:2]-target[4,:2]))
    scale=median_filter(scale,9,mode='nearest')
    shoulders=obs[:,5:7,:2].mean(1)-target[5:7,:2].mean(0)
    diverged=((np.linalg.norm(shift,axis=1)>.065*width) | (abs(scale-1)>.30) |
              (np.linalg.norm(shoulders,axis=1)>.14*height) | ((obs[:,:5,2]>.30).sum(1)<3))
    end=next((i for i in range(first,len(indices)-4) if diverged[i:i+5].all()),len(indices))
    if end<first+.5*fps:return None
    blend=np.clip((end+fps*.65-indices)/(fps*.65),0.,1.);blend=blend*blend*(3-2*blend)
    oldix=np.searchsorted(ix,indices).clip(0,len(ix)-1)
    basis=C[indices,:3,:3]@np.diag([1.,-1.,-1.])
    aim=np.tile(reference,(len(indices),1));aim[:,:2]+=shift*face_z/K[indices][:,[0,1],[0,1]]
    wp=np.einsum('tij,tj->ti',basis,aim)+C[indices,:3,3]
    newroot=roots[oldix]+blend[:,None]*(wp-roots[oldix])
    result={k:archive[k] for k in archive.files}
    for name in ('world_rotations','block_rotations'):
        if name not in result:continue
        original=result[name];r=rot
        if name=='block_rotations':
            block=(C[ix[fi],:3,:3]@np.diag([1.,-1.,-1.])).T@original[fi]
            r=rot@base.transpose(0,2,1)@block
        target_world=basis[:,None]@r
        old=original[oldix];delta=old.transpose(0,1,3,2)@target_world
        v=Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(len(indices),-1,3)*blend[:,None,None]
        result[name]=old@Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(old.shape)
        result[name][blend==0]=old[blend==0]
    if 'block_root_positions'in result:
        result['block_root_positions']=result['block_root_positions'][oldix]+newroot-roots[oldix]
    result.update(indices=indices,root_positions=newroot)
    return result,dict(confirmed_prefix=first,stable_until=end,reference_frame=int(ix[fi]),fit_error_px=error)
