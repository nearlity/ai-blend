"""Recover the exposed sleeve beside an independently observed upside-down face."""
import heapq

import numpy as np


def _sleeve(mask, face, away, height):
    import cv2
    y,x=np.where(mask)
    if not len(x):
        return None
    lo=np.array([x.min(),y.min()]);hi=np.array([x.max()+1,y.max()+1])
    if np.prod(hi-lo)>height*height or (hi-lo).min()<.045*height:
        return None
    region=mask[lo[1]:hi[1],lo[0]:hi[0]].astype('uint8')
    region=cv2.morphologyEx(region,cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
    clear=cv2.distanceTransform(np.pad(region,1),cv2.DIST_L2,3)[1:-1,1:-1]
    py,px=np.where(region)
    coords=np.column_stack((px,py))
    start=face-lo
    nearest=np.argmin(np.linalg.norm(coords-start,axis=1))
    if np.linalg.norm(coords[nearest]-start)>.045*height:
        return None
    sx,sy=coords[nearest]
    cost=np.full(region.shape,np.inf);cost[sy,sx]=0.
    prev=np.full((*region.shape,2),-1,np.int32)
    queue=[(0.,int(sx),int(sy))]
    while queue:
        length,x,y=heapq.heappop(queue)
        if length!=cost[y,x]:
            continue
        for dx,dy,step in ((-1,0,1.),(1,0,1.),(0,-1,1.),(0,1,1.),
                           (-1,-1,1.4142),(-1,1,1.4142),(1,-1,1.4142),(1,1,1.4142)):
            nx,ny=x+dx,y+dy
            if not (0<=nx<region.shape[1] and 0<=ny<region.shape[0] and region[ny,nx]):
                continue
            dist=length+step*(1.+1.9/(.5+clear[ny,nx]))
            if dist<cost[ny,nx]:
                cost[ny,nx]=dist;prev[ny,nx]=x,y;heapq.heappush(queue,(dist,nx,ny))
    side=(coords-start)@away
    dist=cost[py,px]
    valid=np.isfinite(dist)&(side>.042*height)&(np.linalg.norm(coords-start,axis=1)<.40*height)
    if valid.sum()<8:
        return None
    score=np.where(valid,dist+.55*side,-np.inf)
    x,y=coords[np.argmax(score)];path=[]
    while x>=0:
        path.append([x,y]);x,y=prev[y,x]
    path=np.asarray(path,dtype=float)+lo
    lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    if not .080*height<lengths[-1]<.60*height:
        return None
    def at(t):
        return np.array([np.interp(t,lengths,col) for col in path.T])
    wrist=at(min(.020*height,.16*lengths[-1]))
    shoulder=at(.80*lengths[-1])
    samples=np.array([at(t) for t in np.linspace(.22*lengths[-1],.70*lengths[-1],17)])
    axis=shoulder-wrist;axis/=max(1.,np.linalg.norm(axis))
    bend=abs((samples[:,0]-wrist[0])*axis[1]-(samples[:,1]-wrist[1])*axis[0])
    elbow=samples[int(np.argmax(bend))]
    return np.array([shoulder,elbow,wrist])


def observe(image, upper_masks, other_mask, face, rows):
    """Return the visible shoulder, elbow and wrist in this image; missing joints have zero confidence."""
    out=np.zeros((3,3),dtype=np.float32)
    h=image.shape[0]
    y,x=np.where(other_mask)
    if len(x)<16 or not len(upper_masks):
        return out,-1
    other=np.array([np.median(x),np.median(y)])
    away=face-other
    if np.linalg.norm(away)<.055*h:
        return out,-1
    away=away/np.linalg.norm(away)
    probes=[]
    for mask in upper_masks:
        path=_sleeve(np.asarray(mask,bool)&~other_mask,face,away,h)
        if path is not None:
            probes.append(path)
    if not probes:
        return out,-1
    proposals=np.asarray(probes)
    # Require agreement from multiple prompts or an independent pose wrist in
    # the same exposed sleeve. Both arms may receive the same estimator labels.
    dist=np.linalg.norm(proposals[:,None,2]-proposals[None,:,2],axis=2)
    best=np.argmax((dist<.053*h).sum(1))
    agreed=proposals[dist[best]<.053*h]
    guide=np.median(agreed,axis=0)
    joint_rows=[]
    for view,pose in rows:
        for side in (0,1):
            limb=np.asarray(pose)[[5+side,7+side,9+side]]
            if limb[-1,2]<.18 or not np.isfinite(limb).all():
                continue
            err=np.linalg.norm(limb[2,:2]-guide[2])
            if err<.055*h:
                joint_rows.append((view,side,limb,err))
    if len(agreed)<2 and len({r[0] for r in joint_rows})<2:
        return out,-1
    out[1:,:2]=guide[1:];out[1:,2]=.62
    if joint_rows:
        arms=np.array([row[2] for row in joint_rows])
        for joint in (0,1,2):
            valid=(arms[:,joint,2]>.35)&(np.linalg.norm(arms[:,joint,:2]-guide[joint],axis=1)<.062*h)
            if valid.any():
                measured=np.median(arms[valid,joint,:2],axis=0)
                out[joint,:2]=measured if joint==0 else .75*guide[joint]+.25*measured
                out[joint,2]=.64
    sides=[r[1] for r in joint_rows if r[2][2,2]>.4]
    ident=(int(np.mean(sides)>.5) if len(sides)>=3 and abs(np.mean(sides)-.5)>.35 else -1)
    return out,ident


def _match(before, after, arm):
    import cv2
    h,w=before.shape[:2]
    elbow,wrist=arm[1:,:2]
    length=np.linalg.norm(wrist-elbow)
    if not .016*h<length<.26*h:
        return None
    center=.42*elbow+.58*wrist
    radius=max(13,round(.78*length+.020*h))
    if radius>.20*h:
        return None
    side=2*radius+1
    template=cv2.getRectSubPix(before,(side,side),tuple(center))
    if template.std()<4:
        return None
    mask=np.zeros((side,side),np.uint8)
    p=elbow-center+radius;q=wrist-center+radius
    cv2.line(mask,tuple(np.rint(p).astype(int)),tuple(np.rint(q+.16*(q-p)).astype(int)),255,
             max(6,round(.23*length+.010*h)))
    reach=round(.16*h)
    x0,y0=np.maximum([0,0],np.rint(center-radius-reach).astype(int))
    x1,y1=np.minimum([w,h],np.rint(center+radius+reach+1).astype(int))
    search=after[y0:y1,x0:x1]
    if min(search.shape[:2])<side:
        return None
    hypotheses=[]
    for angle in (-70,-50,-32,-16,0,16,32,50,70):
        mat=cv2.getRotationMatrix2D((radius,radius),angle,1.)
        patch=cv2.warpAffine(template,mat,(side,side))
        region=cv2.warpAffine(mask,mat,(side,side),flags=cv2.INTER_NEAREST)
        scores=cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED,mask=region)
        scores[~np.isfinite(scores)]=-1
        _,score,_,point=cv2.minMaxLoc(scores)
        loc=np.array([x0+point[0]+radius,y0+point[1]+radius])
        predicted=(arm[:,:2]-center)@mat[:,:2].T+loc
        hypotheses.append((score,predicted))
    best,points=max(hypotheses,key=lambda x:x[0])
    if best<.72 or any(score>best-.024 and np.linalg.norm(p[2]-points[2])>.045*h
                       for score,p in hypotheses):
        return None
    fitted=arm.copy();fitted[:,:2]=points
    return fitted,best


def extend(video, fps, size, points, sides):
    """Transfer a confirmed sleeve briefly when the same textured forearm matches back to the source."""
    import cv2
    result=points.copy();ids=sides.copy()
    anchors=np.flatnonzero((points[:,1:,2]>.45).all(1))
    if len(anchors)<2:
        return result,ids
    step=max(2,round(.19*fps))
    lo=max(0,anchors.min()-step);hi=min(len(points)-1,anchors.max()+step)
    cap=cv2.VideoCapture(str(video));images={}
    w=min(768,int(size[0]));h=round(w*size[1]/size[0]);scale=np.array([w,h])/size
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,lo)
        for f in range(lo,hi+1):
            ok,im=cap.read()
            if not ok:break
            images[f]=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
    proposals={}
    for a in anchors:
        for sign in (-1,1):
            arm=points[a].copy();arm[:,:2]*=scale
            for dist in range(1,step+1):
                f=a+dist*sign;p=f-sign
                if f not in images or p not in images or f in anchors:
                    break
                found=_match(images[p],images[f],arm)
                if found is None:break
                moved,confidence=found
                back=_match(images[f],images[p],moved)
                if back is None or np.linalg.norm(back[0][2,:2]-arm[2,:2])>.018*h:
                    break
                arm=moved
                proposals.setdefault(f,[]).append((dist,confidence,moved.copy(),sides[a]))
    for f,rows in proposals.items():
        best=min(rows,key=lambda r:(r[0],-r[1]))
        if any(np.linalg.norm(r[2][2,:2]-best[2][2,:2])>.033*h for r in rows):
            continue
        result[f]=best[2];result[f,:,:2]/=scale
        result[f,1:,2]=.45
        ids[f]=best[3]
    return result,ids


def fit(rig, rotations, roots, indices, cameras, intrinsics, record, fps):
    from . import base_bodies,previs_deck_contact
    from .previs_interaction_legs import _chain
    from .previs_profile_crop import _ray_sphere
    with np.load(record['path'],allow_pickle=False) as archive:
        if not {'upper_limb_points','upper_limb_side'}<=set(archive.files):
            return
        samples=archive['upper_limb_points'][indices]
        labels=archive['upper_limb_side'][indices]
    active=np.flatnonzero((samples[:,1:,2]>.3).all(1))
    if len(active)<2 or not np.any(np.diff(indices[active])==1):
        return
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    world=previs_deck_contact._positions(rotations,roots,rest)
    local=np.einsum('tvi,tij->tvj',world-cameras[:,None,:3,3],cameras[:,:3,:3])
    def project(point,K):
        return point[:2]/max(.05,-point[2])*[1,-1]*K[[0,1],[0,1]]+K[:2,2]
    # A wrist may be detected on opposite anatomical sides in differently
    # rolled crops. Resolve one arm across the take before touching its FK.
    votes=labels[active][labels[active]>=0]
    if len(votes)>=3 and abs(votes.mean()-.5)>.30:
        side=int(votes.mean()>.5)
    else:
        costs=[]
        for side in (0,1):
            distances=[]
            for i in active:
                joints=local[i,[18+side,20+side]]
                duv=[np.linalg.norm(project(p,intrinsics[i])-q[:2]) for p,q in zip(joints,samples[i,1:])]
                distances.append(.35*duv[0]+duv[1])
            costs.append(np.median(distances))
        side=int(np.argmin(costs))
    collar,upper,lower,hand,palm=13+side,16+side,18+side,20+side,22+side
    corrections={}
    for i in active:
        K=intrinsics[i];cam=cameras[i,:3,:3];goal=samples[i]
        shoulder,elbow,wrist=local[i,[upper,lower,hand]]
        start=local[i,collar];clavicle=np.eye(3)
        if goal[0,2]>.3:
            xy=(goal[0,:2]-K[:2,2])/K[[0,1],[0,1]]
            choices=_ray_sphere(np.zeros(3),np.r_[xy*[1,-1],-1.],start,np.linalg.norm(shoulder-start))
            measured=min(choices,key=lambda p:np.linalg.norm(p-shoulder))
            clavicle=previs_deck_contact._rotate(shoulder-start,measured-start,.88)
        shoulder_fit=start+clavicle@(shoulder-start)
        elbow_fit=shoulder_fit+clavicle@(elbow-shoulder)
        wrist_fit=elbow_fit+clavicle@(wrist-elbow)
        match=_chain(shoulder_fit,elbow_fit,wrist_fit,goal[1:,:2],[.5,1.],K)
        if match is None:
            continue
        mid,end,_=match
        up=previs_deck_contact._rotate(elbow_fit-shoulder_fit,mid-shoulder_fit,np.pi)@clavicle
        fore=previs_deck_contact._rotate(wrist_fit-elbow_fit,end-mid,np.pi)@clavicle
        corrections[i]=[cam@m@cam.T for m in (clavicle,up,fore)]
    if not corrections:
        return
    from mathutils import Matrix,Quaternion
    ident=Quaternion((1.,0.,0.,0.))
    for i in range(len(indices)):
        near=min(corrections,key=lambda t:abs(indices[t]-indices[i]))
        ratio=max(0.,1-abs(indices[near]-indices[i])/max(2.,.18*fps))
        if ratio<=0:
            continue
        turns=corrections[near]
        if i!=near:
            turns=[np.array(ident.slerp(Matrix(t.tolist()).to_quaternion(),ratio).to_matrix()) for t in turns]
        rotations[i,collar]=turns[0]@rotations[i,collar]
        rotations[i,upper]=turns[1]@rotations[i,upper]
        rotations[i,[lower,hand,palm]]=turns[2]@rotations[i,[lower,hand,palm]]
