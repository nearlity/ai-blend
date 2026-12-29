"""Transfer static set geometry between registered cameras in their individual monocular gauges."""
from copy import deepcopy

import numpy as np


def room_background_views(shot, fps, cancel):
    """Extract wall details outside all observed people at several exposures."""
    import cv2
    import json
    from pathlib import Path
    try:from .blockout_fit import exclusion
    except ImportError:from blockout_fit import exclusion
    folder=Path(shot.get('unrefined_camera',shot['camera'])).parent.parent
    people=folder/'people.json'
    if not people.is_file():return []
    man=json.loads(people.read_text('utf8'))
    cap=cv2.VideoCapture(str(folder/'input.mp4'))
    sift=cv2.SIFT_create(nfeatures=2000,contrastThreshold=.014)
    views=[]
    try:
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for frame in sorted({round((count-1)*p) for p in (.21,.57,.68,.78,.86,.94)}):
            cancel()
            if frame<0:continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,image=cap.read()
            if not ok:continue
            h,w=image.shape[:2]
            mask=exclusion(man,frame,fps,w,h)*255
            if mask.all():continue
            factor=min(1.,800./w)
            if factor<1.:
                image=cv2.resize(image,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
                mask=cv2.resize(mask,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)
            h,w=mask.shape
            mask[:max(4,h//24)]=mask[-max(4,h//16):]=0
            mask[:,:4]=mask[:,-4:]=0
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            keys,desc=sift.detectAndCompute(gray,mask)
            if desc is not None and len(keys)>=8:
                views.append((frame,np.float32([k.pt for k in keys]),desc,np.array([w,h]),gray,mask))
    finally:cap.release()
    return views


def _wall_context(before, after, source_mask, target_mask, affine, points):
    """Confirm a second piece of textured background outside the matched feature cluster."""
    import cv2
    height,width=after.shape
    before=cv2.warpAffine(before,affine,(width,height))
    visible=cv2.warpAffine(source_mask,affine,(width,height),flags=cv2.INTER_NEAREST)&target_mask
    hull=np.zeros(after.shape,np.uint8)
    cv2.fillConvexPoly(hull,cv2.convexHull(np.int32(points)),1)
    distance=cv2.distanceTransform(1-hull,cv2.DIST_L2,3)
    radius=max(8,round(height*.03))
    margin=radius+4
    for y in range(margin+2,height-margin,radius):
        for x in range(margin+2,width-margin,radius):
            if distance[y,x]<max(2*radius,.12*height):continue
            window=np.s_[y-margin:y+margin,x-margin:x+margin]
            if not visible[window].all():continue
            patch=before[y-radius:y+radius,x-radius:x+radius]
            if patch.std()<9:continue
            # A flat color or a single straight floor edge can agree in unrelated rooms.
            minor=cv2.cornerEigenValsAndVecs(patch,5,3)[:,:,1]
            if minor.mean()<.00004:continue
            score=cv2.matchTemplate(after[window],patch,cv2.TM_CCOEFF_NORMED).max()
            if score>=.90:return True
    return False


def shared_wall_patch(previous, current):
    """Local only. A match on a door or trim does not register a whole camera."""
    import cv2
    matcher=cv2.BFMatcher()
    best=None
    observed=[]
    for a,src,old,size,source,source_mask in previous:
        for b,dst,new,other_size,target,target_mask in current:
            forward=matcher.knnMatch(old,new,k=2)
            back=matcher.knnMatch(new,old,k=2)
            matched=[m for m,n in forward if m.distance<.84*n.distance and
                     back[m.trainIdx][0].trainIdx==m.queryIdx and
                     back[m.trainIdx][0].distance<.84*back[m.trainIdx][1].distance]
            if len(matched)<8:continue
            x=src[[m.queryIdx for m in matched]]
            y=dst[[m.trainIdx for m in matched]]
            matrix,inside=cv2.findHomography(x,y,cv2.RANSAC,3.)
            if matrix is None:continue
            x,y=x[inside.ravel()>0],y[inside.ravel()>0]
            if len(x)<6:continue
            # SIFT can report several orientations of a single corner.
            keep=[]
            for i in range(len(x)):
                if not keep or (np.linalg.norm(x[keep]-x[i],axis=1).min()>3 and
                                np.linalg.norm(y[keep]-y[i],axis=1).min()>3):
                    keep.append(i)
            if len(keep)<6:continue
            x,y=x[keep],y[keep]
            if min(cv2.contourArea(cv2.convexHull(u))/np.prod(s)
                   for u,s in ((x,size),(y,other_size)))<.012:continue
            # A cropped, returning wall should still preserve local orientation
            # and scale, even where an extrapolated homography would be unsafe.
            affine,valid=cv2.estimateAffine2D(x,y,ransacReprojThreshold=4.)
            if affine is None or valid.sum()<.72*len(x):continue
            singular=np.linalg.svd(affine[:,:2],compute_uv=False)
            if np.linalg.det(affine[:,:2])<=0 or not (.30<singular.min()<=singular.max()<3.4
                                                      and singular.max()<2*singular.min()):continue
            if not _wall_context(source,target,source_mask,target_mask,affine,y):continue
            observed.append([a,b])
            if best is None or len(x)>best['distinct_points']:
                best=dict(frames=[a,b],distinct_points=len(x),local_only=True)
    if best and best['distinct_points']>=8 and len({a for a,b in observed})>=2 and len({b for a,b in observed})>=2:
        best['supporting_pairs']=observed
        return best
    return None


def camera_sample(shot, track, intrinsics, focal_track, raw, size, man, fps, exclusion):
    import cv2
    w,h=size
    t=round((len(track)-1)*.27)
    idx=np.asarray(raw['indices'])
    j=int(np.argmin(abs(idx-t)))
    k=intrinsics if focal_track is None else focal_track[t]
    basis=np.diag([1/w,1/h,1.]) @ k @ np.diag([1.,-1.,-1.]) @ track[t,:3,:3].T
    depth=cv2.resize(raw['depth'][j].astype('f4'),(96,64))*shot.get('metric_scale',1.)
    mask=cv2.resize(exclusion(man,int(idx[j]),fps,w,h),(96,64),interpolation=cv2.INTER_NEAREST)
    depth[mask==0]=np.nan
    return basis,track[t,:3,3],depth


def transfer(link, previous, current, support, cameras, limits, cover_ground, matrices, size):
    from uuid import uuid4
    try:from .blockout_spec import mesh_parts
    except ImportError:from blockout_spec import mesh_parts
    rows,source=previous
    src,eye,depth=source
    dst,camera,observed=current
    h=np.asarray(link['homography'])
    yy,xx=np.mgrid[0:64:2,0:96:2]
    p=np.stack([(xx+.5)/96,(yy+.5)/64,np.ones_like(xx)],-1) @ h.T
    u,v=(p[...,:2]/p[...,2:])*[96,64],p[...,2]
    uv=u.astype(int)
    valid=((u[...,0]>=0)&(u[...,0]<96)&(u[...,1]>=0)&(u[...,1]<64)&(v>.2))
    target=observed[uv[...,1].clip(0,63),uv[...,0].clip(0,95)]
    before=depth[yy,xx]*v
    valid &= np.isfinite(before)&np.isfinite(target)&(before>.05)&(target>.05)
    if valid.sum()<24:return None
    ratios=target[valid]/before[valid]
    ratio=float(np.median(ratios))
    if not .08<ratio<12 or np.median(abs(ratios/ratio-1))>.33:return None
    linear=np.linalg.solve(dst,h@src)*ratio
    if np.linalg.cond(linear)>4:return None
    result=[]
    for base in rows:
        row=deepcopy(base)
        row['id']=uuid4().hex
        for k in ('frames','shot_id'):row.pop(k,None)
        center=camera+linear@(np.array(base['location'])-eye)
        if row['name']=='地面':
            if row['kind']!='BOX':return None
            if support is None:support=float(camera[2]+ratio*(base['location'][2]+.5*base['size'][2]-eye[2]))
            row['location']=[*center[:2],support-.5*row['size'][2]]
            row['size']=[max(2.,v*ratio) for v in row['size'][:2]]+[row['size'][2]]
            cover_ground(row,cameras,matrices,*size)
        else:
            if row['kind'] not in {'BOX','HULL','WEDGE'} or np.any(row.get('rotation',(0,0,0))):return None
            row.setdefault('size',[1.,1.,1.])
            _,verts,faces=mesh_parts(row)[0]
            verts=np.array(verts)@linear.T
            # A registered static wall may never move in front of the new cast.
            distances=-(center+verts[None,:,:]-cameras[:,None,:3,3])
            z=np.einsum('tvi,ti->tv',distances,cameras[:,:3,2]).min(1)
            if np.any(z<np.maximum(.08,limits)):
                # A single radial change of gauge has zero reprojection error in
                # the registered camera. Limit it on moving shots with strong parallax.
                drift=np.einsum('ti,ti->t',cameras[:,:3,3]-camera,cameras[:,:3,2])
                slope=z-drift
                if slope.min()<=.08:return None
                clearance=max(1.,float(np.max((np.maximum(.08,limits)+.02-drift)/slope)))
                baseline=np.linalg.norm(cameras[:,:3,3]-camera,axis=1).max()
                if clearance>2. or baseline*(1.-1./clearance)/slope.min()>.035:return None
                center=camera+(center-camera)*clearance
                verts*=clearance
            row.update(kind='HULL',location=center.tolist(),size=[1.,1.,1.],
                       vertices=verts.tolist(),faces=faces)
        result.append(row)
    return result,dict(mode='REGISTERED_SET',registered_from=link['owner'],background_matches=link['matches'],
                       coverage=link['coverage'],depth_scale=ratio,grounded=True)
