"""Visible-leg fallback: local 2D observations, explicitly schematic geometry."""
import json
from pathlib import Path
import numpy as np


def observe(folder,n,fps,cast_nodes,cast,cancel=lambda:None,match_appearance=True):
    import cv2
    try:from . import person_identity
    except ImportError:import person_identity
    folder=Path(folder);path=folder/'partial-observed.npz';meta=folder/'partial-observed.json'
    if path.exists() and meta.exists():return dict(np.load(path)),json.loads(meta.read_text('utf8'))
    history=json.loads((folder/'people-detections.json').read_text('utf8'))
    ids={str(r['id']) for frame,rows in enumerate(history) if frame/30<n/fps for r in rows if r.get('confidence',0)>.6}
    if n/fps<1.2 or len(ids)<2:return None,None
    cap=cv2.VideoCapture(str(folder/'input.mp4'));w=int(cap.get(3));h=int(cap.get(4))
    if len(ids)>4:cap.release();return None,None
    # Determine spatial windows from actual fragmented detections, not a
    # hard-coded two-person cast. Reject nearly coincident windows.
    centers=[]
    for ident in ids:
        boxes=np.array([r['box'] for rows in history for r in rows if str(r['id'])==ident and r.get('confidence',0)>.6])
        if len(boxes)>=3:centers.append(float(np.median((boxes[:,0]+boxes[:,2])/2)))
    centers=sorted(centers);unique=[]
    for c in centers:
        if not unique or c-unique[-1]>w*.22:unique.append(c)
    if len(unique)<2:cap.release();return None,None
    edges=np.r_[0,(np.array(unique[:-1])+unique[1:])/2,w]
    windows=[[edges[i],h*.08,edges[i+1],h*.88] for i in range(len(unique))]
    from rtmlib import RTMPose
    try:from .runtime import runtime_root
    except ImportError:from runtime import runtime_root
    checkpoint=runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'
    if not checkpoint.is_file():cap.release();return None,None
    model=RTMPose(str(checkpoint),device='cpu');observations=[]
    try:
        for frame in range(n):
            cancel()
            ok,image=cap.read()
            if not ok:raise ValueError('局部姿态解码不完整')
            kp,confidence=model(image,bboxes=windows);observations.append(np.concatenate([kp,confidence[:,:,None]],-1))
    finally:cap.release()
    kp=np.array(observations).transpose(1,0,2,3)
    # Require visible knees/ankles and weak/absent facial evidence. Do not use
    # this as a substitute for ordinary whole-body recovery.
    if np.median(kp[:,:,13:17,2])<.3 or np.median(kp[:,:,:5,2])>.4:return None,None
    color_ids=list(range(1,len(windows)+1));matches=[]
    if match_appearance and person_identity.locate():
        tracks=[dict(id=str(i)) for i in range(len(windows))]
        hist=[[dict(id=i,box=b,confidence=1.) for i,b in enumerate(windows)] for _ in range(n)]
        banks=person_identity.extract(str(folder/'input.mp4'),hist,tracks,person_identity.locate())
        try:from .previs_identity import similarity
        except ImportError:from previs_identity import similarity
        from scipy.optimize import linear_sum_assignment
        identities=sorted(set(cast.values()));scores=np.zeros((len(windows),len(identities)))
        for i in range(len(windows)):
            vectors=np.array([r['vector'] for r in banks.get(str(i),[])])
            for j,identity in enumerate(identities):scores[i,j]=max((similarity(vectors,node['vectors']) for node in cast_nodes if cast[(node['shot'],node['track']['id'])]==identity),default=0.)
        rows,cols=linear_sum_assignment(-scores)
        for i,j in zip(rows,cols):color_ids[i]=identities[j];matches.append(dict(part=int(i),color_identity=identities[j],similarity=float(scores[i,j])))
    report=dict(color_ids=color_ids,windows=windows,identity_evidence=matches,mode='observed 2D legs; depth and hidden limbs schematic',fps=fps)
    np.savez_compressed(path,kp=kp);meta.write_text(json.dumps(report),'utf8')
    return dict(kp=kp),report


def fragmented_legs(actors, rows, keypoints, n, fps, width, height):
    """A camera cut into two incomplete lower bodies warrants an independent crop."""
    if len(actors) != 2 or len(rows) != 2 or not 1.2 <= n/fps <= 5:
        return None
    if len({a.get('color_id', a['id']) for a in actors}) != 2:
        return None
    by_source = {tuple(a.get('source_person_ids', [])): a for a in actors}
    if any(a.get('support') or a.get('role_type') or a.get('track_handoffs') for a in actors):
        return None
    # Full coverage needs no continuity repair. Reject ordinary entrances in
    # advance of the more expensive second observation whenever a face or arm
    # remains clearly visible within the originally detected interval.
    if all(r['first']/30 < .17 and r['end']/30 > n/fps-.17 for r in rows):
        return None
    evidence = []
    for r in rows:
        actor = by_source.get((r['person_id'],))
        if actor is None or r['end']-r['first'] < 8:
            return None
        kp = keypoints(r)
        xy = kp[:,:,:2]
        inside = np.all((xy > [2,2]) & (xy < [width-2,height-2]), axis=-1)
        conf = kp[:,:,2]*inside
        upper = ((conf[:,:5] > .45).sum(1) >= 2) | ((conf[:,5:11] > .45).sum(1) >= 2)
        if upper.mean() > .12 or np.mean((conf[:,13:17] > .35).sum(1) >= 2) < .60:
            return None
        evidence.append((actor, r, kp))
    return evidence


def match_fragments(evidence, observed, fps, width):
    """Identify each crop from its measured ankle positions and confirm both shot edges."""
    kp = observed['kp']
    if len(kp) != 2:
        return None
    ankles = kp[:,:,15:17,:2].mean(axis=2)
    # Reject crops that follow the same shoe for a sustained part of the insert.
    if np.mean(np.abs(ankles[0,:,0]-ankles[1,:,0]) > .10*width) < .80:
        return None
    assignments = []
    for actor, row, raw in evidence:
        valid = raw[:,15:17,2].max(axis=1) > .35
        t = np.rint((row['first']+np.flatnonzero(valid))*fps/30).astype(int)
        keep = t < kp.shape[1]
        t = t[keep]
        if len(t) < 5:
            return None
        anchor = raw[valid][keep,15:17,:2].mean(axis=1)
        costs = np.median(np.linalg.norm(ankles[:,t,:]-anchor, axis=-1), axis=1)
        index = int(np.argmin(costs))
        if costs[index] > width*.10 or costs[1-index]-costs[index] < width*.13:
            return None
        joints = kp[index,:,:,2] > .35
        chain = (joints[:,13]&joints[:,15]) | (joints[:,14]&joints[:,16])
        edge = max(4, round(fps*.25))
        if min(chain[:edge].mean(),chain[-edge:].mean()) < .5 or np.min((kp[index,:,13:17,2]>.25).sum(0))<3:
            return None
        assignments.append((index, actor))
    if assignments[0][0] == assignments[1][0]:
        return None
    return [a for _,a in sorted(assignments, key=lambda pair:pair[0])]


def insert_floor(observed, cameras, K, rest):
    """Estimate one common floor from the visible shins, in this camera's gauge."""
    estimates = []
    for i,kp in enumerate(observed['kp']):
        ankles = kp[:,15:17,:2]
        length = np.linalg.norm(kp[:,13:15,:2]-ankles,axis=2)
        good = (kp[:,13:15,2]>.3) & (kp[:,15:17,2]>.3) & (length>10)
        if not good.any():
            continue
        calf = np.mean(np.linalg.norm(rest[i,[7,8]]-rest[i,[4,5]],axis=1))
        depth = np.clip(K[0,0]*calf/max(80.,np.median(length[good])),1.,8.)
        rays = np.concatenate([ankles,np.ones_like(ankles[:,:,:1])],axis=2)@np.linalg.inv(K).T
        z = cameras[:,2,3:4]+np.einsum('ti,tji->tj',cameras[:,2,:3],rays*[1,-1,-1])*depth
        estimates.append(np.median(z[good])-.075)
    return float(np.median(estimates)) if estimates else float(np.median(cameras[:,2,3]))-.6


def complete(observations,report,cameras,K,floor,rest,prior=None):
    """Whole FK characters: observed lower limbs, explicit hidden-body prior.

    A foot insert still owns a complete 24-bone character. No cropped mesh or
    identity is created per frame. The camera alone crops the upper body.
    """
    from scipy.ndimage import gaussian_filter1d,median_filter
    from scipy.spatial.transform import Rotation
    try:from .previs_geometry import MODEL_TO_BODY,PARENTS
    except ImportError:from previs_geometry import MODEL_TO_BODY,PARENTS
    def align(a,b):
        a=a/max(np.linalg.norm(a),1e-8);b=b/max(np.linalg.norm(b),1e-8)
        cross=np.cross(a,b);norm=np.linalg.norm(cross)
        if norm<1e-7:
            if a@b>0:return np.eye(3)
            axis=np.cross(a,[1,0,0] if abs(a[0])<.8 else [0,1,0]);axis/=np.linalg.norm(axis)
            return Rotation.from_rotvec(np.pi*axis).as_matrix()
        return Rotation.from_rotvec(cross/norm*np.arctan2(norm,a@b)).as_matrix()
    kp=observations['kp'];result=[];poses_rest=rest
    for person in range(len(kp)):
        rest=poses_rest[person] if np.ndim(poses_rest)==3 else poses_rest
        data=kp[person,:,13:17].copy();n=len(data)
        for j in range(4):
            valid=data[:,j,2]>.25
            if not valid.any():raise ValueError('脚部观测不完整')
            for axis in range(2):data[:,j,axis]=np.interp(np.arange(n),np.flatnonzero(valid),data[valid,j,axis])
        data[:,:,:2]=gaussian_filter1d(median_filter(data[:,:,:2],size=(3,1,1),mode='nearest'),1.,axis=0)
        length=np.linalg.norm(data[:,:2,:2]-data[:,2:,:2],axis=2)
        calf=(np.linalg.norm(rest[7]-rest[4])+np.linalg.norm(rest[8]-rest[5]))/2
        depth=float(np.clip(K[0,0]*calf/max(80,np.median(length)),1.,8.))
        local=np.concatenate([data[:,:,:2],np.ones((n,4,1))],axis=2)@np.linalg.inv(K).T*depth
        points=np.einsum('tij,tkj->tki',cameras[:,:3,:3],local*[1,-1,-1])+cameras[:,None,:3,3]
        points[:,:,2]+=(floor+.075-np.min(points[:,2:,2],axis=1))[:,None]
        ident=report['color_ids'][person];pose=(prior or {}).get(ident)
        # Use an adjacent observed upper-body articulation. Without evidence,
        # relaxed arms are preferable to a disconnected or T-pose body.
        articulation=np.tile(np.eye(3),(24,1,1))
        if pose is not None:
            for j in range(1,24):
                articulation[j]=pose[PARENTS[j]].T@pose[j]
                if j in (3,6,9,12,15):
                    vector=Rotation.from_matrix(articulation[j]).as_rotvec();limit=.25 if j==15 else .12
                    articulation[j]=Rotation.from_rotvec(vector*min(1.,limit/max(np.linalg.norm(vector),1e-8))).as_matrix()
        else:
            articulation[16]=Rotation.from_euler('z',-1.1).as_matrix();articulation[17]=Rotation.from_euler('z',1.1).as_matrix()
        yaw=np.pi/2 if person<len(kp)/2 else -np.pi/2
        facing=Rotation.from_euler('z',yaw).as_matrix()@MODEL_TO_BODY
        world=np.empty((n,24,3,3));roots=np.empty((n,3))
        leg_height=np.mean([np.linalg.norm(rest[4]-rest[1])+np.linalg.norm(rest[7]-rest[4]),np.linalg.norm(rest[5]-rest[2])+np.linalg.norm(rest[8]-rest[5])])
        for f in range(n):
            # A single pelvis links both legs; hidden hips are never fitted to
            # low-confidence offscreen keypoints.
            root=points[f,2:].mean(axis=0);root[2]=floor+.075+leg_height*.9
            roots[f]=root;world[f,0]=facing
            for j in range(1,24):world[f,j]=world[f,PARENTS[j]]@articulation[j]
            for side,(hip,knee,ankle,toe) in enumerate(((1,4,7,10),(2,5,8,11))):
                h=root+facing@(rest[hip]-rest[0]);target=points[f,2+side];axis=target-h
                l1=np.linalg.norm(rest[knee]-rest[hip]);l2=np.linalg.norm(rest[ankle]-rest[knee]);dist=np.linalg.norm(axis);axis/=max(dist,1e-8)
                dist=np.clip(dist,abs(l1-l2)+.01,l1+l2-.005)
                bend=points[f,side]-h;bend-=axis*(bend@axis)
                if np.linalg.norm(bend)<.03:
                    bend=facing@np.array([0,0,1.]);bend-=axis*(bend@axis)
                bend/=max(np.linalg.norm(bend),1e-8)
                along=(l1*l1-l2*l2+dist*dist)/(2*dist);k=h+axis*along+bend*np.sqrt(max(0,l1*l1-along*along))
                a=h+axis*dist
                world[f,hip]=align(facing@(rest[knee]-rest[hip]),k-h)@facing
                world[f,knee]=align(facing@(rest[ankle]-rest[knee]),a-k)@facing
                world[f,ankle]=world[f,toe]=facing
        result.append(dict(identity=ident,indices=np.arange(n),world_rotations=world,root_positions=roots,points=points,prior_used=pose is not None))
    return result

