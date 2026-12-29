"""Check an editable floor against the depth-clipped frusta of an outdoor cut."""
import numpy as np


# Keep these in step with the previsualization camera in previs_scene.py.
CLIP_NEAR = .01
CLIP_FAR = 10000.
EXTERIOR_CLIP_FAR = 2000.
_FRONT_EDGE = [[0,1],[1,2],[2,3],[3,0]]
_FRUSTUM_EDGES = np.array([*_FRONT_EDGE,*[[a+4,b+4] for a,b in _FRONT_EDGE],
                           *[[a,a+4] for a in range(4)]])


def is_open_ground(layout):
    return bool(isinstance(layout,dict) and layout.get('setting')=='outdoor'
                and layout.get('space')=='open_ground' and layout.get('ceiling')=='open')


def cover(ground, cameras, intrinsics, size, *, clip=EXTERIOR_CLIP_FAR):
    """Fit the floor to the union of all camera-frustum plane sections."""
    if ground.get('kind') != 'BOX' or ground.get('name') != '地面':
        return None
    w,h = size
    center = np.array(ground['location'][:2])
    extent = np.array(ground['size'][:2])*.5
    height = ground['location'][2]+ground['size'][2]*.5
    corners = np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1]])
    rays = (corners @ np.linalg.inv(intrinsics).swapaxes(-1,-2))*[1,-1,-1]
    rays = rays @ cameras[:,:3,:3].swapaxes(-1,-2)
    vertices = cameras[:,None,:3,3]+np.concatenate((rays*CLIP_NEAR,rays*clip),axis=1)
    tail,head = [vertices[:,_FRUSTUM_EDGES[:,i]] for i in range(2)]
    dz = head[:,:,2]-tail[:,:,2]
    alpha = np.divide(height-tail[:,:,2],dz,out=np.full(dz.shape,-1.),where=np.abs(dz)>1e-10)
    active = (alpha >= 0.) & (alpha <= 1.)
    if not active.any():
        return None
    bounds = tail[active,:2]+(head[active,:2]-tail[active,:2])*alpha[active,None]
    # A conservative margin absorbs small camera-key interpolation and the
    # boundary plane after evaluation in native Blender floating point.
    low = np.minimum(center-extent,bounds.min(0)-5.)
    high = np.maximum(center+extent,bounds.max(0)+5.)
    center=(low+high)*.5
    size=high-low
    if max(size.max(),np.abs(center).max())>10000.:
        return dict(state='uncovered',reason='scene_bounds_exceed_editable_floor')
    ground['location'][:2] = center.tolist()
    ground['size'][:2] = size.tolist()
    return dict(state='covered',exposures=len(cameras), visible_floor_exposures=int(active.any(1).sum()),
                bounds_m=[low.tolist(),high.tolist()],clip_depth_m=clip)


def upper_palette(samples):
    """Estimate the dominant upper-plate color outside independent body masks."""
    if not samples:
        return None
    try:from .previs_standard_observe import content_bounds
    except ImportError:from previs_standard_observe import content_bounds
    values = []
    for frame,image,_,known in samples:
        top,bottom = content_bounds(image)
        # Require paired, nearly symmetric encoded bars. A dark skyline
        # alone does not shift the region, even in night exteriors.
        if min(top,len(image)-bottom)<2 or abs(top+bottom-len(image))>max(2,len(image)*.025):
            top,bottom=0,len(image)
        stop = top+max(1,round(.30*(bottom-top)))
        rgb = image[top:stop:2,::2,::-1][known[top:stop:2,::2]]
        if len(rgb) >= 40:
            values.append((int(frame),rgb))
    if not values:
        return None
    pixels = np.concatenate([colors for _,colors in values])
    quantized = (pixels.astype(np.int32)//16) @ [256,16,1]
    modal = np.bincount(quantized,minlength=4096).argmax()
    rgb = np.rint(np.median(pixels[quantized==modal],axis=0)).astype(int)
    unit = rgb / 255.
    linear = np.where(unit<=.04045,unit/12.92,((unit+.055)/1.055)**2.4)
    return dict(srgb=rgb.tolist(),linear=linear.tolist(),source_exposures=[f for f,_ in values])


def _open_edges(image,visible):
    """Use continuous edges rather than extending short trunk edges into a doorway."""
    import cv2
    h,w=visible.shape
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edge=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),30,70)
    edge[~visible]=0
    # A long cap, jamb, roof line or repeated upright fence posts is positive
    # evidence for architecture even if much of the surface is green.
    lines=cv2.HoughLinesP(edge,1,np.pi/180,24,minLineLength=.19*h,maxLineGap=.024*h)
    posts=[]
    for x,y,X,Y in (() if lines is None else lines[:,0]):
        if abs(X-x)>.30*w or abs(Y-y)>.32*h:
            return
        if abs(X-x)<.09*abs(Y-y) and abs(Y-y)>.2*h and all(abs(x-p)>.035*w for p in posts):
            posts.append(x)
    if len(posts)>=3:
        return
    return edge


def _foliage(image,depth,known,visible,edge):
    """Test each exposure independently of the layout caption and actor color."""
    import cv2
    h,w=known.shape
    hue,sat,val=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    green=(hue>28)&(hue<95)&(sat>36)&(val>30)&visible
    band=round(.45*h)
    upper=green[:band]&known[:band]
    if upper.mean()<.17 or green[round(.75*h):].mean()<.31:
        return
    # Check for visible gaps underneath the crown outside all person boxes.
    opening=(visible&~green)[round(.34*h):round(.58*h)].mean(1)
    if np.percentile(opening,75)<.15 or (edge[:band][upper]>0).mean()<.065:
        return
    # Inverse depth of a perspective plane is affine, even on an oblique wall.
    v,u=np.where(upper)
    distances=depth[v,u]
    if not np.isfinite(distances).all() or np.min(distances)<=.05:
        return
    A=np.column_stack((u/w,v/h,np.ones(len(v))))
    residual=np.abs(distances*(A@np.linalg.lstsq(A,1./distances,rcond=None)[0])-1.)
    if np.median(residual)<.035 or np.percentile(residual,80)<.1:
        return
    # Fit separated leaf masses while keeping the gaps open.
    mask=green&known
    mask[round(.51*h):]=False
    closed=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),'uint8'))
    radius=cv2.distanceTransform(closed,cv2.DIST_L2,5)
    maxima=(radius==cv2.dilate(radius,np.ones((21,21),'uint8')))&(radius>.075*h)
    ranges=[]
    for y,x in sorted(zip(*np.where(maxima)),key=lambda p:-radius[p]):
        r=float(radius[y,x])
        if any(abs(x-u)<max(.18*w,1.2*(r+d)) for u,_,d,_,_ in ranges):
            continue
        yy,xx=np.ogrid[:h,:w]
        region=mask&((xx-x)**2+(yy-y)**2<(1.3*r)**2)
        if region.sum()<.008*h*w:
            continue
        distance=float(np.median(depth[region]))
        rgb=np.median(image[region,::-1],axis=0)/255.
        ranges.append((int(x),int(y),r,distance,rgb))
        if len(ranges)==4:
            break
    if len(ranges)>=2:
        return ranges


def tree_groups(samples,visible,layout,frame,unproject,floor,clearance):
    """Ground sparse canopy proxies only in an independently observed open view."""
    if (not is_open_ground(layout) or layout.get('far_boundary')!='continues'
            or len(samples)<3 or len(samples)!=len(visible)):
        return
    labels={word for item in (layout.get('landmarks') or ()) for word in str(item).lower().split()}
    if (not labels.intersection({'tree','trees','woodland','forest','canopy','foliage','vegetation'})
            or labels.intersection({'building','buildings','house','wall','walls','door','doorway',
                                    'gate','facade','bleachers','railing','railings'})):
        return
    groups={}
    for (t,image,depth,known),(_,_,_,seen) in zip(samples,visible):
        edge=_open_edges(image,seen)
        if edge is None:
            return
        found=_foliage(image,depth,known,seen,edge)
        if found:
            groups[t]=found
    if frame not in groups or len(groups)<max(3,.72*len(samples)):
        return
    h,w=known.shape
    volumes=[]
    witnesses=[]
    for x,y,r,distance,_ in groups[frame]:
        matches=[]
        support=[]
        for exposure,rows in groups.items():
            q=min(rows,key=lambda other:abs(other[0]-x))
            if (abs(q[0]-x)<max(.09*w,.63*(q[2]+r)) and abs(q[1]-y)<.18*h
                    and .63<q[3]/distance<1.6):
                matches.append(q)
                support.append(int(exposure))
        if len(matches)<max(3,.55*len(groups)):
            continue
        d=max(clearance+1.,distance)
        center=unproject(x,y,d)
        width=np.linalg.norm(unproject(x+1.42*r,y,d)-center)
        crown=unproject(x,y-r,d)[2]-center[2]
        height=center[2]-floor
        if not .15<width<8. or not .08<crown<height or height>12.:
            continue
        # The trunk and a tapered crown are one closed editable volume.
        # Keep apertures open and leave the measured ground at its own level.
        low=max(.12*height,height-crown)
        rings=[(.0,.085),(low*.91,.085),(low,.55),(height,1.),(height+.68*crown,.78),
               (height+crown,.34)]
        angle=np.arange(8)*np.pi/4
        vertices=[[float(width*s*np.cos(a)),float(width*s*np.sin(a)),float(z)]
                  for z,s in rings for a in angle]
        faces=[list(range(7,-1,-1)),list(range(len(vertices)-8,len(vertices)))]
        for i in range(0,len(vertices)-8,8):
            for j in range(8):
                a,b=i+j,i+(j+1)%8
                faces.append([a,b,b+8,a+8])
        colors=np.median([item[4] for item in matches],axis=0)
        linear=np.where(colors<=.04045,colors/12.92,((colors+.055)/1.055)**2.4)
        volumes.append((np.array([center[0],center[1],floor]),vertices,faces,linear.tolist()))
        witnesses.append(support)
    if len(volumes)>=2:
        return volumes,dict(source_exposures=sorted(groups),groups=len(volumes),tree_exposures=witnesses)


def _rim(image,visible,camera,K,floor):
    """Fit a circular border in the measured support plane."""
    import cv2
    h,w=visible.shape
    _,s,v=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    bright=v.astype(float)-.55*s
    up=np.roll(bright,5,axis=0)
    down=np.roll(bright,-5,axis=0)
    y,x=np.where((bright>np.maximum(up,down)+21)&(s<100)&(v>85)&visible)
    keep=(y>.5*h)&(y<.93*h)
    y,x=y[keep],x[keep]
    if len(x)<30:return
    rays=np.column_stack((x,y,np.ones(len(y))))@np.linalg.inv(K).T*[1,-1,-1]@camera[:3,:3].T
    keep=rays[:,2]<-.07
    rays=rays[keep]
    x,y=x[keep],y[keep]
    p=(rays*((floor-camera[2,3])/rays[:,2])[:,None])[:,:2]
    if len(x)<30:return
    if len(p)>1200:
        ids=np.linspace(0,len(p)-1,1200,dtype=int)
        p,x=p[ids],x[ids]
    left=np.flatnonzero(x<np.percentile(x,25))
    right=np.flatnonzero(x>np.percentile(x,75))
    middle=np.flatnonzero((x>np.percentile(x,35))&(x<np.percentile(x,65)))
    if min(map(len,[left,right,middle]))<3:return
    # Draw deterministic hypotheses spanning the entire detected arc.
    rng=np.random.default_rng(0)
    a,b,c=[p[rng.choice(ix,240)] for ix in [left,middle,right]]
    m=np.stack([b-a,c-a],axis=1)
    ok=abs(np.linalg.det(m))>.01
    if not ok.any():return
    m=m[ok]
    r=np.linalg.solve(m,.5*np.sum(m*m,axis=2)[...,None])[:,:,0]
    centers=r+a[ok]
    radii=np.linalg.norm(r,axis=1)
    lengths=np.linalg.norm(centers,axis=1)
    valid=(radii>.13*lengths)&(radii<.5*lengths)&(radii>.65)&(radii<9.)
    if not valid.any():return
    centers=centers[valid];radii=radii[valid]
    direction=centers/np.linalg.norm(centers,axis=1)[:,None]
    delta=p[None,:,:]-centers[:,None,:]
    distance=np.linalg.norm(delta,axis=2)/radii[:,None]
    mask=(abs(distance-1.)<.07)&(np.sum(delta*direction[:,None,:],axis=2)<0)
    fraction=np.sum(delta*(direction[:,None,::-1]*[1.,-1.]),axis=2)/radii[:,None]
    takes,ids=np.where(mask)
    bins=np.clip((6.+fraction[takes,ids]*5.55).astype(int),0,11)
    votes=np.bincount(takes*12+bins,minlength=12*len(mask)).reshape(-1,12)
    # Dense texture in a single sector must not dominate a long visible arc.
    score=np.sum(np.sqrt(votes),axis=1)
    idx=np.argmax(score)
    center=centers[idx];radius=radii[idx]
    if (mask[idx].mean()<.34 or np.count_nonzero(votes[idx]>=4)<9
            or min(votes[idx,:3].sum(),votes[idx,-3:].sum())<10):
        return
    return center+camera[:2,3],radius


def planting_edge(visible,cameras,matrices,floor,actors,trees):
    """Require a repeatable ground arc surrounding actual raised vegetation."""
    positions=np.asarray(actors)
    if (not trees or not positions.size or positions.ndim!=2 or positions.shape[1]<2
            or not np.isfinite(positions).all()):
        return
    measured=[]
    for t,image,_,seen in visible:
        K=matrices if matrices.ndim==2 else matrices[t]
        found=_rim(image,seen,cameras[t],K,floor)
        if found:
            center,radius=found
            measured.append([t,*center,radius])
    if len(measured)<max(3,.6*len(visible)):
        return
    values=np.array(measured)
    x,y,r=np.median(values[:,1:],axis=0)
    center=np.array([x,y])
    good=(np.linalg.norm(values[:,1:3]-center,axis=1)<.16*r)&(abs(values[:,3]-r)<.13*r)
    if (good.sum()<max(3,.6*len(visible)) or
            np.min(np.linalg.norm(positions[:,:2]-center,axis=1))<r+.45 or
            min(np.linalg.norm(np.array(obj['location'][:2])-center) for obj in trees)>.5*r):
        return
    # A low closed curb, keeping its centre open. A path that crosses the
    # observed ring has already vetoed it, including when hidden by a person.
    sides=28
    profile=[(r,0.),(r,.075),(r-.09,.075),(r-.09,0.)]
    vertices=[[float(rad*np.cos(a)),float(rad*np.sin(a)),z]
              for rad,z in profile for a in np.arange(sides)*(2*np.pi/sides)]
    faces=[]
    for level in range(len(profile)):
        a=level*sides
        b=(level+1)%len(profile)*sides
        for i in range(sides):
            j=(i+1)%sides
            faces.append([a+i,a+j,b+j,b+i])
    return dict(location=[float(x),float(y),float(floor)],vertices=vertices,faces=faces,
                color=[.41,.44,.37]),dict(source_exposures=values[good,0].astype(int).tolist(),radius_m=float(r))
