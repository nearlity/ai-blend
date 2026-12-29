"""Very small silhouette proxies from visible background evidence."""
import numpy as np

def silhouettes(image,known,*,detailed=False):
    import cv2
    h,w=image.shape[:2];yy,xx=np.mgrid[:h,:w];rgb=image[:,:,::-1]/255.;hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    green=(rgb[:,:,1]>rgb[:,:,0]*1.09)&(rgb[:,:,1]>rgb[:,:,2]*1.04)&(rgb[:,:,1]>.12)&known
    green[:int(h*.08)]=False
    result=[]
    # A single sloping silhouette, not nine unrelated depth columns.
    xs=[];tops=[];bottoms=[]
    for x in range(0,w,8):
        ys=np.where(green[:,x:min(w,x+8)].any(1))[0]
        if len(ys)>=4:xs.append(x+4);tops.append(np.percentile(ys,12));bottoms.append(np.percentile(ys,95))
    if len(xs)>=5 and green.sum()>w*h*.045:
        left=max(0,int(min(xs)-8));right=min(w-1,int(max(xs)+8));fit=np.polyfit(xs,tops,1)
        bottom=min(h*.85,float(np.percentile(bottoms,80)));a=float(np.clip(np.polyval(fit,left),0,bottom-3));b=float(np.clip(np.polyval(fit,right),0,bottom-3))
        # Almost level vegetation is one box; otherwise one four-corner wedge.
        if abs(a-b)<h*.1:a=b=min(a,b)
        result.append(dict(name='远景轮廓',polygon=[[left,bottom],[left,a],[right,b],[right,bottom]],mask=green,color=[.49,.51,.48]))
    # Broad neutral/timber masses. Exclude sky and the lower ground band.
    sky=(hsv[:,:,2]>155)&((rgb[:,:,2]>rgb[:,:,0]*1.07)|(hsv[:,:,1]<35))&(yy<h*.64)
    neutral=(hsv[:,:,1]<115)&(hsv[:,:,2]>35)&(hsv[:,:,2]<220)&(rgb[:,:,0]<rgb[:,:,1]*1.01)&(rgb[:,:,2]>rgb[:,:,0]*1.03)
    # Brown soil is not a building. Timber candidates are limited to upper
    # silhouettes without a dominant vegetation slope and cannot span ground.
    timber=(hsv[:,:,0]<30)&(hsv[:,:,1]>35)&(hsv[:,:,2]<155)&(yy<h*.7)&(green.sum()<w*h*.045)
    mask=(neutral|timber)&known&(~green)&(~sky)&(yy>h*.28)&(yy<h*.89)
    binary=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,21),'uint8'))
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary)
    regions=[(j,s) for j,s in enumerate(stats[1:],1) if s[4]>w*h*.012 and s[2]>w*.09 and s[3]>h*.13]
    regions=sorted(regions,key=lambda t:t[1][4],reverse=True)[:3]
    # Join split pieces of one low wall only when both have a common baseline.
    if len(regions)>1:
        combined=[s for _,s in regions];bottom=np.array([s[1]+s[3] for s in combined])
        ordered=sorted(combined,key=lambda s:s[0]);gap=max(b[0]-a[0]-a[2] for a,b in zip(ordered,ordered[1:]))
        if np.ptp(bottom)<h*.09 and max(s[1] for s in combined)>h*.30 and gap<w*.28:
            select=np.isin(labels,[j for j,_ in regions]);ys,x=np.where(select);regions=[(-1,np.array([x.min(),ys.min(),np.ptp(x)+1,np.ptp(ys)+1,len(x)]))];labels=np.where(select,-1,labels)
    for j,s in regions:
        x,y,bw,bh,area=map(int,s);selected=(labels==j)&mask
        if selected.sum()<w*h*.007:continue
        # Measure the upper edge in strips before discarding pixel noise.
        profiles=[]
        for u in range(x,x+bw,4):
            ys=np.where(selected[:,u:min(w,u+4)].any(1))[0]
            if len(ys)>2:profiles.append([u,float(np.percentile(ys,10))])
        if len(profiles)<2:continue
        xs,ys=np.array(profiles).T;lo=y+bh;top_l=float(np.percentile(ys[xs<x+bw*.4],25)) if any(xs<x+bw*.4) else float(y)
        top_r=float(np.percentile(ys[xs>x+bw*.6],25)) if any(xs>x+bw*.6) else float(y)
        mid=(xs>x+bw*.3)&(xs<x+bw*.7);peak=float(np.percentile(ys[mid],10)) if mid.any() else min(top_l,top_r)
        poly=[[x,lo],[x,top_l]]
        if peak<min(top_l,top_r)-h*.035:poly.append([x+bw*.5,peak])
        poly.extend([[x+bw,top_r],[x+bw,lo]])
        # Keep offset ridges, changes in eave height and adjoining rooflines
        # when the visible background supports a continuous trace.
        if detailed and len(xs)>=7 and np.diff(xs).max()<=max(8,bw*.12):
            smooth=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(ys,2,mode='edge'),5),axis=1)
            profile=np.column_stack((xs+2,np.minimum(smooth,lo-1))).astype('float32')
            profile[0,0],profile[-1,0]=x,x+bw
            tolerance=max(1.25,h*.012)
            outline=cv2.approxPolyDP(profile,tolerance,False).reshape(-1,2)
            while len(outline)>12:
                tolerance*=1.3
                outline=cv2.approxPolyDP(profile,tolerance,False).reshape(-1,2)
            poly=[[x,lo],*outline.tolist(),[x+bw,lo]]
        result.append(dict(name='背景占位',polygon=poly,mask=selected,color=[.60,.60,.59]))
    return result

def skyline(image, known):
    """Sample a broad sky-to-land transition outside the measured human masks."""
    import cv2
    h,w = known.shape
    luma = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(float)
    band = max(2,round(h*.018))
    step = max(3,w//32)
    columns = []
    for x in range(0,w-step+1,step):
        stripe = slice(x,x+step)
        valid = known[:,stripe].mean(axis=1)>.6
        values = np.median(luma[:,stripe],axis=1)
        options = []
        for y in range(max(2*band,int(.20*h)),min(h-2*band,int(.80*h))):
            if not valid[y-2*band:y+2*band].all():
                continue
            above = values[y-2*band:y]
            below = values[y:y+2*band]
            contrast = np.mean(above)-np.mean(below)
            if contrast > max(6.,2*np.std(above)):
                options.append((contrast,y))
        if options:
            columns.append([x+step/2,max(options)[1]])
    if len(columns)<12:
        return None
    coords = np.asarray(columns)
    x,y = coords.T
    # The horizon may slope, but a nearer actor or patch of dark ground must
    # not pull the far ridge down to an unrelated edge.
    best = None
    for i in range(len(x)-1):
        for j in range(i+1,len(x)):
            if x[j]-x[i] < .32*w:
                continue
            fit = y[i]+(x-x[i])*(y[j]-y[i])/(x[j]-x[i])
            good = abs(y-fit)<max(2.,.037*h)
            if best is None or good.sum()>best.sum():
                best = good
    if best is None or best.sum()<10 or x[best].min()>.19*w or x[best].max()<.81*w:
        return None
    xs = np.linspace(0,w,12)
    ys = np.interp(xs,x[best],y[best])
    return np.column_stack((xs,ys))


def terrain_backdrop(samples,cameras,intrinsics,source_size,distance,floor):
    """Fit one open strip to the ridge in several views; reserve alternate views for checks."""
    frames = []
    h,w = samples[0][1].shape[:2]
    for f,image,z,known in samples:
        profile = skyline(image,known)
        if profile is None:
            continue
        cam = cameras[f]
        scale = np.diag([w/source_size[0],h/source_size[1],1.])
        k = scale @ (intrinsics if intrinsics.ndim==2 else intrinsics[f])
        rays = (np.c_[profile,np.ones(len(profile))]@np.linalg.inv(k).T*[1,-1,-1]) @ cam[:3,:3].T
        frames.append((f,profile,cam,k,rays))
    if len(frames)<4:
        return None
    center = np.median(cameras[:,:2,3],axis=0)
    # Changing viewpoints can see opposite sides of a plane. A distant ring
    # stays behind the performers throughout the track, including reverse views.
    radius = max(150.,12.*distance)+np.linalg.norm(cameras[:,:2,3]-center,axis=1).max()
    def intersections(cam,rays):
        xy = cam[:2,3]-center
        a = np.sum(rays[:,:2]**2,axis=1)
        b = rays[:,:2] @ xy
        t = (-b+np.sqrt(b*b+a*(radius*radius-xy@xy)))/np.maximum(a,1.e-9)
        pts = cam[:3,3]+rays*t[:,None]
        return np.arctan2(pts[:,1]-center[1],pts[:,0]-center[0]),pts
    angles = np.arange(56)*(2*np.pi/56)
    values = [[] for _ in angles]
    for i,(_,_,cam,k,rays) in enumerate(frames):
        if i%3==1:
            continue
        theta,pts = intersections(cam,rays)
        for sector,z in zip(np.rint(theta*len(angles)/(2*np.pi)).astype(int)%len(angles),pts[:,2]):
            values[sector].append(z)
    valid = [i for i,v in enumerate(values) if v]
    if len(valid)<4:
        return None
    heights = np.interp(angles,angles[valid],[np.median(values[i]) for i in valid],period=2*np.pi)
    missing = np.array([i for i,v in enumerate(values) if not v],dtype=int)
    heights[missing] = np.maximum(heights[missing],floor)
    errors = []
    for _,pixels,cam,k,rays in frames[1::3]:
        theta,pts = intersections(cam,rays)
        pts[:,2] = np.interp(theta,angles,heights,period=2*np.pi)
        local = (pts-cam[:3,3]) @ cam[:3,:3]
        if np.any(local[:,2]>=-.1):
            return None
        proj = (local*[1,-1,-1]) @ k.T
        errors.extend(abs(pixels[:,1]-proj[:,1]/proj[:,2]))
    if np.median(errors)>.065*h or np.percentile(errors,85)>.125*h:
        return None
    xy = np.column_stack((np.cos(angles),np.sin(angles)))
    ridge = np.column_stack((center+xy*radius,heights))
    base = np.column_stack((center+xy*.94*radius,np.full(len(xy),min(floor-.02,heights.min()-.05))))
    vertices = np.concatenate((ridge,base))
    n = len(ridge)
    faces = [[i,i+n,(i+1)%n+n,(i+1)%n] for i in range(n)]
    origin = vertices.mean(axis=0)
    return origin.tolist(),(vertices-origin).tolist(),faces,dict(
        source_views=len(frames),held_views=len(frames[1::3]),held_median_fraction=float(np.median(errors)/h),
        radius_m=float(radius),background_depth_m=float(distance),observed_sectors=valid,filled_sectors=missing.tolist())


def extruded_polygon(polygon,unproject,depth,back,thickness,floor=None):
    front=np.array([unproject(x,y,depth) for x,y in polygon]);n=len(front)
    verts=np.concatenate([front,front-back*thickness])
    if floor is not None:
        # Keep the observed roof/hill outline. Extend its two lower corners to
        # the common support plane instead of suspending an image-shaped slab.
        verts[[0,n-1,n,2*n-1],2]=floor
        verts[:,2]=np.maximum(verts[:,2],floor)
    center=verts.mean(0)
    faces=[list(range(n-1,-1,-1)),list(range(n,2*n))]+[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
    return center.tolist(),(verts-center).tolist(),faces
