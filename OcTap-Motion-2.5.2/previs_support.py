"""Conservative stationary foreground support for a moving-camera previs.

This is a seated-support hypothesis, not semantic chair recognition. It only
activates for a distinctive, sustained foreground pose with background support.
Joint articulation is never changed, and all changes are derived observations.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.spatial.transform import Rotation
try:
    from . import previs_geometry as g,previs_background
except ImportError:
    import previs_geometry as g,previs_background


def candidate(rows, fps):
    if len(rows)<2:return None
    scored=[]
    for row in rows:
        R=row['rotations'];ix=row['indices']
        if len(ix)<8*fps or np.max(np.diff(ix),initial=1)>1:continue
        hip=np.stack([np.degrees(Rotation.from_matrix(R[:,0].transpose(0,2,1)@R[:,j]).magnitude()) for j in (1,2)],1)
        knee=np.stack([np.degrees(Rotation.from_matrix(R[:,j-3].transpose(0,2,1)@R[:,j]).magnitude()) for j in (4,5)],1)
        strong=(hip.min(1)>32)&(knee.min(1)>55);score=float(strong.mean())
        scored.append((score,row,strong))
    scored.sort(key=lambda x:x[0],reverse=True)
    if not scored or scored[0][0]<.6 or (len(scored)>1 and scored[1][0]>.45):return None
    score,row,strong=scored[0]
    others=[np.median(r['roots'][:,2]) for r in rows if r is not row]
    if np.median(row['roots'][:,2])>=np.median(others)*.9:return None
    indices=row['indices'];support=gaussian_filter1d(strong.astype(float),max(1.,fps/12))>.6
    valid=np.flatnonzero(support)
    if len(valid)<fps*5:return None
    first,last=int(indices[valid[0]]),int(indices[valid[-1]])
    # Sustained sitting is required on both ends; brief crouches are not seats.
    if last-first<fps*6:return None
    return row,dict(first=first,last=last,score=score,kind='SEATED',assumption='persistent foreground seated support')


def solve(rows,K,E,fps,video,people,cancel=lambda:None):
    found=candidate(rows,fps)
    if found is None:return E,None,{}
    row,support=found
    R,quality=previs_background.track(video,people,K,len(E),fps,cancel)
    supported=np.array([q.get('inliers',0)>=15 for q in quality])
    if supported[1:].mean()<.85:return E,None,dict(support_rejected='insufficient continuous background')
    if np.max(Rotation.from_matrix(R).magnitude())<np.radians(2):return E,None,dict(support_rejected='no corroborating camera motion')
    ix=row['indices'];keep=(ix>=support['first'])&(ix<=support['last']);I=ix[keep]
    relative=np.einsum('tji,tj->ti',R[I],row['roots'][keep]);point=np.median(relative[:min(round(fps),len(I))],axis=0)
    C=gaussian_filter1d(median_filter(point-relative,size=(11,1),mode='nearest'),max(1.,fps/4),axis=0,mode='nearest')
    centers=np.stack([np.interp(np.arange(len(E)),I,C[:,j]) for j in range(3)],1);centers-=centers[0]
    result=np.tile(np.eye(4),(len(E),1,1));result[:,:3,:3]=R;result[:,:3,3]=-np.einsum('tij,tj->ti',R,centers)
    support['person_id']=row['person_id'];support['run']=row['run']
    return result,support,dict(support_camera=support,continuous_background=quality,motion_policy='background bearings and persistent seated foreground; approximate translation')


def anchor(roots,indices,support):
    result=roots.copy();keep=(indices>=support['first'])&(indices<=support['last']);fixed=np.median(roots[keep],axis=0)
    result[keep]=fixed
    # Keep the offset continuous when the person stands and walks away.
    before=indices<support['first'];after=indices>support['last']
    result[before]+=fixed-roots[np.flatnonzero(keep)[0]]
    result[after]+=fixed-roots[np.flatnonzero(keep)[-1]]
    return result,dict(support,root=fixed.tolist())


def joint_positions(rotations,roots,rest):
    P=np.zeros((len(roots),24,3));P[:,0]=roots
    for j in range(1,24):P[:,j]=P[:,g.PARENTS[j]]+np.einsum('tij,j->ti',rotations[:,g.PARENTS[j]],rest[j]-rest[g.PARENTS[j]])
    return P


def ground_frame(world_rows,bodies):
    """Level the common world using a robust support plane, not each camera."""
    from scipy.optimize import least_squares
    points=[]
    for row in world_rows:
        if row.get('support'):continue
        P=joint_positions(row['world_rotations'],row['root_positions'],(bodies['joints'][row['kind']]@g.MODEL_TO_BODY)*row.get('height_scale',1.))
        feet=P[np.arange(len(P)),7+np.argmin(P[:,[7,8],2],axis=1)];points.extend(feet[::3])
    if len(points)<30:return None
    P=np.array(points);X=np.c_[P[:,:2],np.ones(len(P))]
    if min(np.ptp(P[:,:2],axis=0))<.3:return None
    coef=least_squares(lambda c:X@c-P[:,2],[0,0,float(np.median(P[:,2]))],loss='soft_l1',f_scale=.1).x
    if np.linalg.norm(coef[:2])>np.tan(np.radians(25)) or np.median(abs(X@coef-P[:,2]))>.22:return None
    normal=np.r_[-coef[:2],1.];normal/=np.linalg.norm(normal)
    T=np.eye(4);T[:3,:3]=Rotation.align_vectors([[0,0,1]],normal[None])[0].as_matrix();T[2,3]=-coef[2]/np.sqrt(1+sum(coef[:2]**2))+.07
    return T


def pan_support(rows,cameras,bodies,fps,quality):
    """A stable support foot disambiguates a strongly panning/zooming shot.

    This changes the shared translation gauge, preserving every projection.
    Walking sequences with both feet moving relative to the pelvis are excluded.
    """
    if 'focal_px' not in quality:return cameras,rows,None
    scored=[];n=len(cameras)
    for row in rows:
        if len(row['indices'])<n*.95:continue
        P=joint_positions(row['world_rotations'],np.zeros_like(row['root_positions']),(bodies['joints'][row['kind']]@g.MODEL_TO_BODY)*row.get('height_scale',1.))
        for joint in [7,8]:
            spread=float(np.linalg.norm(P[:,joint].std(0)))
            if spread<.14:scored.append((spread,row,P[:,joint],joint))
    if not scored:return cameras,rows,None
    _,row,relative,joint=min(scored,key=lambda r:r[0]);ix=row['indices'];feet=row['root_positions']+relative
    if np.linalg.norm(np.ptp(feet,axis=0))<1:return cameras,rows,None
    fixed=np.median(feet[:max(1,int(fps*.5))],axis=0);offset=fixed-feet
    offset=gaussian_filter1d(offset,max(.6,fps*.035),axis=0,mode='nearest')
    shift=np.stack([np.interp(np.arange(n),ix,offset[:,j]) for j in range(3)],1)
    cameras=cameras.copy();cameras[:,:3,3]+=shift
    for r in rows:r['root_positions']=r['root_positions']+shift[r['indices']]
    return cameras,rows,dict(kind='PAN_STANDING_REFERENCE',person_id=row['person_id'],joint=joint,
        assumption='continuous supported leg during background-confirmed pan and zoom',max_common_translation=float(np.linalg.norm(shift,axis=1).max()))
