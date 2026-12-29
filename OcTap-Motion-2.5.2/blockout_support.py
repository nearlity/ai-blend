"""Fit a local raised support only when feet, source depth and a ledge agree."""
import numpy as np

try:
    from . import previs_geometry as geo
    from . import blockout_occlusion as occlusion
    from .previs_presence import observed_boxes
    from .blockout_spec import primitive
except ImportError:
    import previs_geometry as geo
    import blockout_occlusion as occlusion
    from previs_presence import observed_boxes
    from blockout_spec import primitive


def _surface(feet, floor, fps):
    """Approximate the top through recurrent stance phases, never a ballistic arc."""
    from scipy.ndimage import gaussian_filter1d
    if len(feet) < max(8, fps * 1.15):
        return None
    low = feet[np.arange(len(feet)), np.argmin(feet[:,:,2], axis=1)]
    if np.percentile(low[:,2], 10)-floor < .29 or np.percentile(low[:,2], 90)-floor > 1.4:
        return None
    smoothed = gaussian_filter1d(feet, max(.7, fps*.05), axis=0, mode='nearest')
    vel = np.gradient(smoothed, axis=0)*fps
    stable = ((np.linalg.norm(vel,axis=2) < .68) & (abs(vel[:,:,2]) < .23)
              & (feet[:,:,2] < low[:,None,2]+.07))
    # Reject isolated turning points. Keep only short contiguous contacts
    # made by the *same* foot, spread over the duration of the track.
    for side in range(2):
        edges = np.flatnonzero(np.diff(np.r_[False,stable[:,side],False].astype(int)))
        for start,end in edges.reshape(-1,2):
            if end-start < max(3,round(.12*fps)):
                stable[start:end,side] = False
    good = np.flatnonzero(stable.any(1))
    if len(good)<max(.24*len(feet),fps*.35) or np.ptp(good)<.60*len(feet):
        return None
    origin = np.median(low[:,:2],axis=0)
    xy = low[:,:2]-origin
    _,_,basis = np.linalg.svd(xy,full_matrices=False)
    coord = xy@basis.T
    # A gentle incline can explain a walk between two heights. Fit only
    # along the travel direction; two free tilt angles overfit a narrow path.
    along=coord[:,0]
    if np.ptp(along[good])>.45:
        slope, top=np.linalg.lstsq(np.c_[along[good],np.ones(len(good))],low[good,2],rcond=None)[0]
    else:
        slope,top=0.,np.median(low[good,2])
    if abs(slope)>.27 or np.percentile(abs(low[:,2]-(top+along*slope)),90)>.12:
        return None
    # The ankle/toe joint lies above the contact sole.
    top -= .045
    extent=np.min(coord,axis=0)-.25, np.max(coord,axis=0)+.25
    if np.max(extent[1]-extent[0])>5 or np.prod(extent[1]-extent[0])>12:
        return None
    return low,origin,basis,extent,float(top),float(slope)


def _ledge(image, depth, box, foot_uv, actor_depth):
    """A horizontal source edge at the shoes with coherent, co-depth pixels below."""
    import cv2
    height,width=image.shape[:2]
    left,top,right,bottom=box
    w,h=right-left,bottom-top
    if (h<height*.16 or h>height*.52 or w<24 or bottom>.91*height or top<.035*height
            or left<.02*width or right>.98*width):
        return False
    if abs(foot_uv[1]-bottom)>.24*h or not left-.13*w<foot_uv[0]<right+.13*w:
        return False
    cx=(left+right)*.5
    x0=max(0,int(cx-.85*w));x1=min(width,int(cx+.85*w))
    y0=max(0,int(bottom-.12*h));y1=min(height,int(bottom+.32*h))
    patch=cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(patch,24,60)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,15,minLineLength=.52*w,maxLineGap=6)
    if lines is None or not any(abs(v-y)<.22*(u-x) for x,y,u,v in lines[:,0]):
        return False
    def patch_depth(u1,u2,v1,v2):
        dh,dw=depth.shape
        xa,xb=np.clip(np.round((cx+np.array([u1,u2])*w)*dw/width).astype(int),0,dw)
        ya,yb=np.clip(np.round((top+np.array([v1,v2])*h)*dh/height).astype(int),0,dh)
        crop=depth[ya:yb,xa:xb]
        valid=crop[np.isfinite(crop)&(crop>0)]
        return float(np.median(valid)) if len(valid)>=4 else np.nan
    surface=patch_depth(-.32,.32,1.04,1.22)
    sides=[patch_depth(-1.15,-.85,.27,.53),patch_depth(.85,1.15,.27,.53)]
    far=max((d for d in sides if np.isfinite(d)),default=0.)
    return bool(.80*actor_depth<surface<1.28*actor_depth and far>1.40*surface)


def _landing(along, height, top, slope):
    """Try a level landing and a ramp when a single slope misses planted feet."""
    if np.ptp(along)<1.0 or np.ptp(height)<.12 or np.percentile(abs(height-top-along*slope),90)<.06:
        return None
    # Orient the travel coordinate uphill so the candidate can only level
    # out at the lower end. A slope reversal would invent a dip in the deck.
    sign=1 if slope>0 else -1
    x=along*sign
    groups=np.array_split(np.arange(len(x)),4)
    def line(v,h):
        gradient=np.clip(np.dot(v-v.mean(),h-h.mean())/max(np.sum((v-v.mean())**2),1e-8),0.,.27)
        return gradient,float(np.mean(h-gradient*v))
    def held_out(v):
        error=[]
        for held in groups:
            use=np.ones(len(v),bool);use[held]=False
            m,b=line(v[use],height[use])
            error.append(np.mean(abs(height[held]-(m*v[held]+b))))
        return np.array(error)
    linear=held_out(x)
    best=None; loss=np.mean(linear)*.82
    for bend in np.percentile(x,[30,40,50,60,70]):
        v=np.maximum(0,x-bend)
        score=held_out(v)
        if (score<linear).sum()<3 or np.mean(score)>=loss:
            continue
        m,b=line(v,height)
        if m>.04:
            loss=np.mean(score);best=(float(bend)*sign,sign,m,b)
    return best


def _hull(candidate, floor):
    low,origin,basis,(lo,hi),top,slope=candidate
    landing=_landing((low[:,:2]-origin)@basis[0],low[:,2]-.045,top,slope)
    if landing:
        bend,sign,gradient,level=landing
        # Two planar tops meet along one shared edge. The bottom ring and sides
        # use the same six points, so this is still a single watertight mesh.
        xy=np.array([[lo[0],lo[1]],[bend,lo[1]],[hi[0],lo[1]],
                     [hi[0],hi[1]],[bend,hi[1]],[lo[0],hi[1]]])
        if np.linalg.det(basis)<0:
            xy=xy[[5,4,3,2,1,0]]
        z=level+gradient*np.maximum(0,(xy[:,0]-bend)*sign)
        faces=[[0,5,4,1],[1,4,3,2],[6,7,10,11],[7,8,9,10]]+[
            [i,(i+1)%6,(i+1)%6+6,i+6] for i in range(6)]
    else:
        xy=np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])
        if np.linalg.det(basis)<0:
            xy=xy[::-1]
        z=top+xy[:,0]*slope
        faces=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
    world=xy@basis+origin
    verts=np.r_[np.c_[world,np.full(len(xy),floor)],np.c_[world,z]]
    center=(verts.min(0)+verts.max(0))*.5
    return primitive('HULL','高台占位',location=center.tolist(),size=np.ptp(verts,axis=0).tolist(),
                     color=[.55,.55,.53],vertices=(verts-center).tolist(),
                     faces=faces)


def raised_platforms(shot, man, video, depth_data, cameras, K, joints, floor, fps, cancel):
    if floor is None or len(shot['actors'])<3:
        return [],[]
    tracks={t['id']:t for t in man.get('tracks',[])}
    candidates=[];levels={};foot_paths={}
    all_boxes={i:observed_boxes(t,np.arange(len(cameras)),man['fps'],fps) for i,t in tracks.items()}
    for actor in shot['actors']:
        origins=actor.get('source_person_ids',[])
        if len(origins)!=1 or origins[0] not in tracks or actor.get('support') or actor.get('schematic'):
            continue
        with np.load(actor['data'],allow_pickle=False) as data:
            ix=data['indices']
            if len(ix)<max(8,fps*1.15) or np.max(np.diff(ix))>1:
                continue
            own=all_boxes[origins[0]][ix]
            good=own[np.isfinite(own[:,0])]
            if len(good)<.65*len(ix):
                continue
            h=(good[:,3]-good[:,1])/man['height']
            if not .16<np.median(h)<.52 or np.percentile(h,90)>.56:
                continue
            R=data['world_rotations'];roots=data['root_positions']
            rest=joints[0 if actor['kind']=='BASE_1' else 1]@geo.MODEL_TO_BODY
            positions={0:roots}
            for j in (1,2,4,5,7,8,10,11):
                parent=geo.PARENTS[j]
                positions[j]=positions[parent]+np.einsum('tij,j->ti',R[:,parent],rest[j]-rest[parent])
            feet=np.stack([positions[10],positions[11]],axis=1)
            low=feet[np.arange(len(ix)),feet[:,:,2].argmin(1)]
            foot_paths[origins[0]]=np.full((len(cameras),3),np.nan)
            foot_paths[origins[0]][ix]=low
            levels[origins[0]]=np.full(len(cameras),np.nan)
            observed=np.isfinite(own[:,0])
            levels[origins[0]][ix[observed]]=feet[observed,:,2].min(1)
            candidate=_surface(feet,floor,fps)
            if candidate is not None:
                candidates.append((origins[0],ix,candidate))
    # A low reference floor on its own is insufficient. A concurrently
    # observed actor on a distinctly lower level must support the hypothesis.
    candidates=[row for row in candidates if any(
        i!=row[0] and np.count_nonzero(levels[row[0]][row[1]]-z[row[1]]>.22)>=max(.45*len(row[1]),fps*.5)
        for i,z in levels.items())]
    if not candidates and len(foot_paths)<2:
        return [],[]
    import cv2
    cap=cv2.VideoCapture(str(video));counts={i:0 for i,_,_ in candidates};tried=counts.copy()
    try:
        indices=depth_data['indices'];depth=depth_data['depth']
        sample_indices=np.unique(np.linspace(0,len(indices)-1,min(10,len(indices))).astype(int))
        fronts=[]
        for di in sample_indices:
            cancel()
            f=int(indices[di]);cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,image=cap.read()
            if not ok:continue
            z=depth[di]*shot.get('metric_scale',1.)
            cam=cameras[f]
            hints=[(ident,all_boxes[ident][f],(feet[f]-cam[:3,3])@cam[:3,:3]*[1,-1,-1])
                   for ident,feet in foot_paths.items() if np.isfinite(feet[f,0]) and np.isfinite(all_boxes[ident][f,0])]
            front=occlusion.observe(image,z,hints,cam,K[f])
            if front is not None:
                fronts.append((f,front))
            for ident,ix,candidate in candidates:
                if f<ix[0] or f>ix[-1] or not np.isfinite(all_boxes[ident][f,0]):
                    continue
                foot=candidate[0][f-ix[0]]
                camera=cameras[f];p=(foot-camera[:3,3])@camera[:3,:3]*[1,-1,-1]
                tried[ident]+=1
                if p[2]>.1 and _ledge(image,z,all_boxes[ident][f],geo.project(p,K[f]),p[2]):
                    counts[ident]+=1
    finally:
        cap.release()
    rows=[];report=[]
    for ident,ix,candidate in candidates:
        if counts[ident]<max(3,.6*tried[ident]):
            continue
        row=_hull(candidate,floor)
        vertices=np.asarray(row['vertices'])+row['location']
        # Refuse any proxy that would cover another actor's visible body at
        # any camera orientation. This check is deliberately conservative.
        obscures=False
        for f,camera in enumerate(cameras):
            cv=(vertices-camera[:3,3])@camera[:3,:3]*[1,-1,-1]
            if cv[:,2].min()<=.1:
                obscures=True;break
            uv=geo.project(cv,K[f]);left,top=uv.min(0);right,bottom=uv.max(0)
            for other,boxes in all_boxes.items():
                if other==ident or not np.isfinite(boxes[f,0]):continue
                x,y,r,b=boxes[f]
                if min(right,r)-max(left,x)>.2*(r-x) and min(bottom,b-.1*(b-y))-max(top,y)>.12*(b-y):
                    # The empty corner of an inclined deck's image bounding
                    # rectangle is not an occluder. Check the actual silhouette.
                    visible_bottom=b-.1*(b-y)
                    body=np.float32([[x,y],[r,y],[r,visible_bottom],[x,visible_bottom]])
                    area,_=cv2.intersectConvexConvex(cv2.convexHull(uv.astype('float32')),body)
                    if area>.024*(r-x)*(b-y):
                        obscures=True;break
            if obscures:break
        if obscures:continue
        row['id']='raised-support-'+ident
        rows.append(row)
        report.append(dict(person_id=ident,surface_samples=counts[ident],tested_samples=tried[ident],
                           top_z=candidate[4],slope=candidate[5],floor_z=float(floor),
                           top_profile='ramp_landing' if len(vertices)==12 else 'plane'))
    front=occlusion.geometry(fronts,len(sample_indices),cameras,K,all_boxes,floor)
    if front is not None:
        rows.append(front[0]);report.append(front[1])
    return rows,report
