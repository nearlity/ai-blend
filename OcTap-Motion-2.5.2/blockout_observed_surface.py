"""Static background surfaces supported by depth and colour in multiple source views."""
import numpy as np


def geometry(pixel, z, matrix, k):
    rays = np.column_stack(((pixel[:,0]-k[0,2])/k[0,0], -(pixel[:,1]-k[1,2])/k[1,1], -np.ones(len(z))))
    return (z[:,None]*rays)@matrix[:3,:3].T+matrix[:3,3]


def supported(samples, cameras, intrinsics, stride, *, reference=None):
    if len(samples) < 3:
        return None
    t,img,z,mask = (max(samples,key=lambda row:np.count_nonzero(row[3]))
                    if reference is None else samples[reference])
    h,w = mask.shape
    y,x = np.mgrid[stride//2:h:stride,stride//2:w:stride]
    u,v = x.ravel(),y.ravel()
    def lens(frame):
        return intrinsics[frame] if intrinsics.ndim == 3 else intrinsics
    world = geometry(np.column_stack((u,v)), z[v,u], cameras[t], lens(t))
    valid = mask[v,u] & np.isfinite(world).all(1) & (z[v,u]>.05)
    color = img[v,u].astype(float)
    votes = np.zeros(len(world),int)
    for other,image,depth,known in samples:
        if other == t:
            continue
        local = (world-cameras[other,:3,3])@cameras[other,:3,:3]
        z2 = -local[:,2]
        k = lens(other)
        uv = np.column_stack((k[0,0]*local[:,0],-k[1,1]*local[:,1]))/np.maximum(.01,z2[:,None])+k[:2,2]
        pos = np.rint(np.nan_to_num(uv,nan=-1,posinf=-1,neginf=-1)).clip(-1,max(h,w)).astype(int)
        inside = (pos[:,0]>=0)&(pos[:,0]<w)&(pos[:,1]>=0)&(pos[:,1]<h)&(z2>.05)
        xx,yy = pos[:,0].clip(0,w-1), pos[:,1].clip(0,h-1)
        stable_depth = abs(depth[yy,xx]-z2) < np.maximum(.09,.16*z2)
        stable_colour = np.mean(abs(image[yy,xx].astype(float)-color),axis=1) < 28.
        votes += inside & known[yy,xx] & stable_depth & stable_colour
    valid &= votes >= min(2,len(samples)-1)
    return t,x,y,world,valid.reshape(x.shape),color.reshape(*x.shape,3),votes


def panels(samples, cameras, intrinsics, background_depth):
    """Fit connected, approximately planar areas; unsupported cells stay empty."""
    import cv2
    try:
        from .blockout_spec import primitive
    except ImportError:
        from blockout_spec import primitive
    sample = supported(samples,cameras,intrinsics,5)
    if sample is None:
        return [],{}
    frame,x,y,world,valid,color,_ = sample
    if valid.sum() < 30:
        return [],{}
    view,img,depth,_ = next(row for row in samples if row[0]==frame)
    k = intrinsics[view] if intrinsics.ndim==3 else intrinsics
    z = depth[y,x]
    # Region growth follows neighbouring surface samples, separated by depth steps or colour edges.
    used = np.zeros_like(valid)
    regions = []
    for iy,ix in zip(*np.where(valid)):
        if used[iy,ix]:
            continue
        used[iy,ix] = True
        region,front = [],[(iy,ix)]
        while front:
            ry,rx = front.pop()
            region.append((ry,rx))
            for dy,dx in ((0,-1),(0,1),(-1,0),(1,0)):
                ny,nx=ry+dy,rx+dx
                if not (0<=ny<valid.shape[0] and 0<=nx<valid.shape[1] and valid[ny,nx] and not used[ny,nx]):
                    continue
                if abs(z[ny,nx]-z[ry,rx])>.09*z[ry,rx] or np.mean(abs(color[ny,nx]-color[ry,rx]))>15:
                    continue
                used[ny,nx]=True
                front.append((ny,nx))
        if len(region)>=12:
            regions.append(region)
    objects=[]
    for region in sorted(regions,key=len,reverse=True)[:20]:
        ry,rx=np.asarray(region).T
        if len(region)>.64*valid.size or min(np.ptp(ry),np.ptp(rx))<2:
            continue
        pixels=np.column_stack((x[ry,rx],y[ry,rx]))
        plane=np.column_stack((pixels,np.ones(len(rx))))
        inv=1/z[ry,rx]
        coeff=np.linalg.lstsq(plane,inv,rcond=None)[0]
        if np.quantile(abs(plane@coeff-inv)/inv,.8)>.09:
            continue
        # A hull spanning a person or an unobserved opening must not fill it in.
        grid=np.zeros(valid.shape,np.uint8);grid[ry,rx]=1
        contours,_=cv2.findContours(grid,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        edge=max(contours,key=cv2.contourArea)
        poly=cv2.approxPolyDP(edge,1.0,True).reshape(-1,2)
        if not 3<=len(poly)<=16:
            continue
        coverage=np.zeros_like(grid);cv2.fillPoly(coverage,[poly],1)
        if np.sum(coverage*grid)<.90*np.sum(coverage):
            continue
        uv=np.column_stack((x[poly[:,1],poly[:,0]],y[poly[:,1],poly[:,0]]))
        denom=np.column_stack((uv,np.ones(len(uv))))@coeff
        if np.min(denom)<=0:
            continue
        distance=np.maximum(1/denom,background_depth+.12)
        front=geometry(uv,distance,cameras[frame],k)
        # Recessing a proxy behind the cast is acceptable only while its parallax
        # remains close to the measured surface in every corroborating view.
        original=geometry(uv,1/denom,cameras[frame],k)
        def project(points,t):
            local=(points-cameras[t,:3,3])@cameras[t,:3,:3]
            lens=intrinsics[t] if intrinsics.ndim==3 else intrinsics
            return (local[:,:2]*[1,-1])*[lens[0,0],lens[1,1]]/np.maximum(-local[:,2:],.01)
        if any(np.max(np.linalg.norm(project(front,t)-project(original,t),axis=1)) > .03*img.shape[1]
               for t,_,_,_ in samples):
            continue
        vertices=np.concatenate((front,front-cameras[frame,:3,2]*max(.035,.018*np.median(distance))))
        n=len(front);center=vertices.mean(0)
        faces=[list(range(n-1,-1,-1)),list(range(n,2*n))]+[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
        tone=float(np.clip(.09+.57*np.median(color[ry,rx])/255,.10,.62))
        objects.append(primitive('HULL','背景结构面',location=center.tolist(),vertices=(vertices-center).tolist(),
                                 faces=faces,size=[1,1,1],color=[tone*.98,tone,tone*1.02]))
    return objects,dict(observed_background_panels=len(objects),reference_frame=int(frame),verified_cells=int(valid.sum()))
