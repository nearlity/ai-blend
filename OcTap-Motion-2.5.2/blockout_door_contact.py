"""Fit a hinged door to an observed reaching hand when the leaf grows toward the lens."""
from pathlib import Path

import numpy as np

try:
    from . import blockout_door, motion_smplx
except ImportError:
    import blockout_door, motion_smplx


def _scale(before, after, points, direction):
    import cv2
    if points is None or len(points)<5:
        return None
    options=dict(winSize=(31,31),maxLevel=3)
    moved,ok,_=cv2.calcOpticalFlowPyrLK(before,after,points,None,**options)
    if moved is None:
        return None
    back,back_ok,_=cv2.calcOpticalFlowPyrLK(after,before,moved,None,**options)
    if back is None:
        return None
    good=(ok[:,0]>0)&(back_ok[:,0]>0)&(abs(back-points).max(axis=(1,2))<1.5)
    a,b=points[good,0],moved[good,0]
    if direction is not None:
        mask=(b[:,0]-a[:,0])*direction>0
        a,b=a[mask],b[mask]
    if len(a)<5:
        return None
    affine,inliers=cv2.estimateAffine2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.)
    if affine is None:
        return None
    hits=inliers.ravel().astype(bool)
    if hits.sum()<5 or np.ptp(a[hits,1])<.46*before.shape[0]:
        return None
    return float(affine[1,1])


def approaching_leaf(video,event,cancel):
    """A rotating upright panel grows vertically on approach; the jamb controls for zoom."""
    import cv2
    wanted={int(f):(l,r) for f,l,r in event['edge_samples']}
    # Use the well-defined edges during the swing, before the person fills the gap.
    peak=event['width_samples'][-1][1]
    wanted={f:p for f,p in wanted.items() if p[1]-p[0]>.3*peak}
    if len(wanted)<5:
        return None
    side=1 if event['side']=='RIGHT' else -1
    cap=cv2.VideoCapture(str(video));clahe=cv2.createCLAHE(3,(8,8));changes=[]
    try:
        first=min(wanted);end=max(wanted)
        if end-first>96:
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        previous=None
        for frame in range(first,end+1):
            cancel();ok,img=cap.read()
            if not ok:
                break
            if img.shape[1]>1280:
                img=cv2.resize(img,(1280,round(img.shape[0]*1280/img.shape[1])),interpolation=cv2.INTER_AREA)
            current=clahe.apply(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
            if previous is not None and frame-1 in wanted and frame in wanted:
                h,w=current.shape
                left,right=np.array(wanted[frame-1])*w/event['sample_width']
                scales=[]
                for anchor,sign,is_leaf in [(right if side==1 else left,side,True),
                                             (left if side==1 else right,-side,False)]:
                    x0,x1=sorted(anchor+sign*w*np.array([.004,.118]))
                    mask=np.zeros_like(previous)
                    mask[round(.035*h):round(.965*h),max(0,round(x0)):max(0,round(x1))]=255
                    pts=cv2.goodFeaturesToTrack(previous,150,.001,max(3,round(w*.004)),mask=mask)
                    scales.append(_scale(previous,current,pts,sign if is_leaf else None))
                if all(s is not None and .94<s<1.06 for s in scales):
                    changes.append(scales[0]/scales[1]-1)
            previous=current
    finally:
        cap.release()
    delta=np.asarray(changes)
    if len(delta)<4 or np.count_nonzero(delta>.006)<3 or np.sum(delta)<.035 or np.median(delta)<.001:
        return None
    return dict(pairs=len(delta),relative_growth=round(float(np.prod(1+delta)-1),4))


def _project(points,frames,camera,K):
    # points and camera rows share a leading timestep axis.
    delta=points-camera[frames,:3,3]
    cv=np.einsum('tji,tj->ti',camera[frames,:3,:3],delta)*[1.,-1.,-1.]
    uv=cv[:,:2]/np.maximum(cv[:,2:],.01)*K[frames][:,[0,1],[0,1]]+K[frames,:2,2]
    return uv,cv[:,2]


def _contact_samples(event,indices,joints,keypoints,start_rate,det_fps,fps,camera,K,width,height):
    raw_indices=np.floor(indices*det_fps/fps+.5).astype(int)-start_rate
    valid=(raw_indices>=0)&(raw_indices<len(keypoints))
    indices,joints,raw_indices=indices[valid],joints[valid],raw_indices[valid]
    edges=np.array(event['edge_samples'])
    within=(indices>=edges[0,0])&(indices<=edges[-1,0])
    sign=1 if event['side']=='RIGHT' else -1
    edge=np.interp(indices,edges[:,0],edges[:,2 if sign==1 else 1])*width/event['sample_width']
    options=[]
    for elbow,wrist,hand_joint in [(7,9,22),(8,10,23)]:
        el,wr=keypoints[raw_indices,elbow],keypoints[raw_indices,wrist]
        extension=wr[:,:2]-el[:,:2]
        good=(within&(el[:,2]>.45)&(wr[:,2]>.50)&(sign*extension[:,0]>.045*width)&
              (abs(edge-wr[:,0])<.12*width)&(wr[:,1]>.06*height)&(wr[:,1]<.955*height))
        hits=np.flatnonzero(good)
        # Do not interpolate across a missing or competing hand.
        runs=np.split(hits,np.flatnonzero(np.diff(indices[hits])!=1)+1)
        run=max(runs,key=len)
        if len(run)>=max(4,.18*fps):
            options.append((run,hand_joint,wr,extension))
    if len(options)!=1:
        return None
    run,hand,wr,extension=options[0]
    fs=indices[run];native=joints[run,hand]
    wrist_uv,_=_project(joints[run,hand-2],fs,camera,K)
    palm_uv,_=_project(native,fs,camera,K)
    # The MCP lies beyond the measured wrist in the direction of reach.
    # Its height remains close to the wrist as the fingers curl over a handle.
    grip_uv=wr[run,:2]+extension[run]*[.48,.12]
    displacement=.35*(wrist_uv[:,0]-wr[run,0])+.65*(palm_uv[:,0]-grip_uv[:,0])
    correction=float(np.clip(np.median(displacement),-.055*width,.055*width))
    return fs,native,grip_uv,correction,hand


def _leaf(row,frames,shot_first):
    sign=1 if row['swing']['side']=='RIGHT' else -1
    axis=np.array([np.cos(row['rotation'][2]),np.sin(row['rotation'][2]),0.])
    normal=np.array([-axis[1],axis[0],0.]); w=row['size'][0]*row['opening'][0]
    hinge=np.asarray(row['location'])+.5*sign*w*axis
    time,angles=np.asarray(row['swing']['keys']).T
    radians=np.radians(np.interp(shot_first+1+frames,time,angles))[:,None]
    if row['swing'].get('toward'):
        radians=-radians
    line=-sign*np.cos(radians)*axis+np.sin(radians)*normal
    face=sign*np.sin(radians)*axis+np.cos(radians)*normal
    return hinge,line*w,face


def _safe(row,whole_bodies,camera,shot):
    # The source may show a hand touching the slab. Protect the face, chest
    # and shoulders of *every* actor in front of this new near-camera leaf.
    width,thickness,height=row['size']
    jamb_width=width*(1-row['opening'][0])/2
    axis=np.array([np.cos(row['rotation'][2]),np.sin(row['rotation'][2]),0.])
    for sign in (-1,1):
        jamb=np.asarray(row['location'])+sign*(width-jamb_width)*.5*axis
        if not blockout_door._wall_clear(jamb,axis,[jamb_width,thickness,height],whole_bodies,camera):
            return False
    for frames,joints in whole_bodies:
        valid=frames+shot['first']+1>=row['frames'][0]
        frames=frames[valid]
        if not len(frames):
            continue
        pts=joints[valid][:,[3,6,9,12,15,16,17]]
        hinge,axis,normal=_leaf(row,frames,shot['first'])
        width=np.linalg.norm(axis[0]);axis/=width
        eye=camera[frames,:3,3];ray=pts-eye[:,None]
        den=np.einsum('tij,tj->ti',ray,normal)
        with np.errstate(divide='ignore',invalid='ignore'):
            t=(np.sum((hinge-eye)*normal,axis=1)[:,None]/den)
            hit=eye[:,None]+t[:,:,None]*ray-hinge
        along=np.einsum('tij,tj->ti',hit,axis)
        obscures=(t>0)&(t<1.04)&(along>-.045)&(along<width+.045)&(abs(hit[:,:,2])<row['size'][2]/2+.05)
        if obscures.any():
            return False
    return True


def _hand_targets(row,frames,keypoints,start_rate,det_fps,fps,camera,K,shot,width,height,contact,hand):
    """Continue a confirmed reach only across adjacent confident wrist observations."""
    sign=1 if row['swing']['side']=='RIGHT' else -1
    times=np.floor(frames*det_fps/fps+.5).astype(int)-start_rate
    visible=(times>=0)&(times<len(keypoints))
    kp=keypoints[np.clip(times,0,len(keypoints)-1)]
    el,wr=kp[:,7+(hand==23)],kp[:,9+(hand==23)]
    extension=wr[:,:2]-el[:,:2]
    grip=wr[:,:2]+extension*[.48,.12]
    hinge,line,face=_leaf(row,frames,shot['first'])
    reach,h=row['swing']['grip']
    handle=hinge+(.5+(reach-.5)*.99)*line-.4*row['size'][1]*face
    handle[:,2]+=(h-.5)*row['size'][2]
    uv,z=_project(handle,frames,camera,K)
    visible&=((frames>=contact[0]-.25*fps)&(frames<=contact[-1]+.85*fps)&
              (wr[:,2]>.50)&(el[:,2]>.45)&
              (grip[:,0]>0)&(grip[:,0]<width)&(grip[:,1]>0)&(grip[:,1]<height)&
              (sign*extension[:,0]>.045*width)&(np.linalg.norm(uv-grip,axis=1)<.083*width))
    runs=np.split(np.flatnonzero(visible),np.flatnonzero(np.diff(frames[visible])!=1)+1)
    run=next((ix for ix in runs if np.isin(contact,frames[ix]).all()),None)
    if run is None:
        return [],[],[]
    # Unproject the observed palm XY at the fitted leaf depth; allow a small
    # residual to the proxy if optical hand placement disagrees with it.
    delta=(grip[run]-uv[run])*z[run,None]/K[frames[run]][:,[0,1],[0,1]]
    aim=handle[run]+.60*np.einsum('tij,tj->ti',camera[frames[run],:3,:2],delta*[1,-1])
    frame=frames[run]
    xy=(wr[run,:2]-K[frame,:2,2])/K[frame][:,[0,1],[0,1]]
    ray=np.einsum('tij,tj->ti',camera[frame,:3,:3],np.c_[xy,np.ones(len(xy))]*[1,-1,-1])
    ray/=np.linalg.norm(ray,axis=1)[:,None]
    targets=[[int(shot['first']+1+f),*p.round(5).tolist()] for f,p in zip(frame,aim)]
    return targets,np.c_[camera[frame,:3,3],ray].round(6).tolist(),handle[run].round(5).tolist()


def fit(video,event,base,body,bodies,camera,intrinsics,width,height,root,floor,fps,shot,man,cancel):
    if not body or not bodies or not base.get('swing') or not event.get('edge_samples'):
        return None
    actor,indices,joints=body
    track=next((t for t in man.get('tracks',[]) if t['id']==event['person_id']),{})
    runs=track.get('runs',[])
    raw=Path(actor.get('raw',''))
    if len(runs)!=1 or len(actor.get('source_person_ids',[]))!=1 or not raw.is_file():
        return None
    K=np.broadcast_to(intrinsics,(len(camera),3,3))
    try:
        keypoints=motion_smplx.read_cache(raw)['kp2d']
    except (ImportError,OSError,RuntimeError,ValueError,KeyError):
        # The optional evidence can be absent in a portable, older project.
        return None
    samples=_contact_samples(event,indices,joints,keypoints,runs[0]['first'],man['fps'],fps,camera,K,width,height)
    if samples is None:
        return None
    optical=approaching_leaf(video,event,cancel)
    if optical is None:
        return None
    fs,palms,observed,correction,hand=samples
    _,depth=_project(palms,fs,camera,K)
    if np.min(depth)<.2:
        return None
    # Fit the depth gauge to the palm rather than changing the wrist pose.
    # Score the actual, hinged local point in both source pixels and metres.
    # A hand can keep pushing after a silhouette hides the upper opening.
    # Evaluate achievable depth through that same continuous reach so a fit
    # from the first few frames cannot bring a later handle too near the lens.
    probe=fs.copy()
    wrist=10 if hand==23 else 9
    elbow=wrist-2
    sign=1 if event['side']=='RIGHT' else -1
    for frame in range(int(fs[-1])+1,int(fs[-1]+.70*fps)+1):
        j=round(frame*man['fps']/fps)-runs[0]['first']
        if j<0 or j>=len(keypoints) or frame not in indices:
            break
        wr,el=keypoints[j,[wrist,elbow]]
        direction=wr[:2]-el[:2]
        if min(el[2],wr[2])<.50 or sign*direction[0]<.045*width or np.linalg.norm(wr[:2]-observed[-1])>.12*width:
            break
        probe=np.append(probe,frame)
    extended_palms=joints[np.searchsorted(indices,probe),hand]
    best=None
    for distance in np.linspace(np.median(depth)+.26,np.median(depth)+1.10,12):
        candidate=blockout_door.geometry(event,camera,K,width,root,floor,fps,shot,fit=(distance,correction))
        if not candidate or not candidate.get('swing') or not _safe(candidate,bodies,camera,shot):
            continue
        hinge,line,face=_leaf(candidate,fs,shot['first'])
        for reach in (.82,.88,.94,.97):
            points=hinge+(.5+(reach-.5)*.99)*line-.40*candidate['size'][1]*face
            points[:,2]=np.median(palms[:,2])
            pix,z=_project(points,fs,camera,K)
            if np.min(z)<.2:
                continue
            points[:,2]+=.72*np.median((pix[:,1]-observed[:,1])*z/K[fs,1,1])
            fraction=float((points[0,2]-floor)/candidate['size'][2])
            if not .25<=fraction<=.68:
                continue
            pix,_=_project(points,fs,camera,K)
            dist=float(np.median(np.linalg.norm(points-palms,axis=1)))
            screen=float(np.median(np.linalg.norm(pix-observed,axis=1)))/width
            if dist>.40 or screen>.078:
                continue
            hold_hinge,hold_line,hold_face=_leaf(candidate,probe,shot['first'])
            hold=hold_hinge+(.5+(reach-.5)*.99)*hold_line-.40*candidate['size'][1]*hold_face
            hold[:,2]=points[0,2]
            sustained=float(np.median(np.linalg.norm(hold-extended_palms,axis=1)))
            score=.30*dist+.70*sustained+3.5*screen
            if best is None or score<best[0]:
                best=score,candidate,reach,fraction,dist,screen
    if best is None:
        return None
    _,row,reach,height_fraction,dist,screen=best
    row['swing']['grip']=[reach,round(height_fraction,5)]
    report=dict(hand='RIGHT' if hand==23 else 'LEFT',frames=[int(fs[0]),int(fs[-1])],
                palm_distance_m=round(dist,4),image_fraction=round(screen,5),**optical)
    report['person_id']=event['person_id']
    report['targets'],report['wrist_rays'],report['handle_points']=_hand_targets(
        row,indices,keypoints,runs[0]['first'],man['fps'],fps,camera,K,shot,width,height,fs,hand)
    return row,report

