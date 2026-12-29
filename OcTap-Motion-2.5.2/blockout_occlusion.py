"""Fit one grounded foreground contour where an observed edge cuts multiple bodies."""
import numpy as np

try:
    from .blockout_spec import primitive
    from . import previs_geometry as geo
except ImportError:
    from blockout_spec import primitive
    import previs_geometry as geo


def _step(gray, depth, u, expected, height, distance):
    """Match a sharp image edge to a sustained step toward the camera below it."""
    h,w=gray.shape
    dh,dw=depth.shape
    u=round(u); x=round(u*dw/w)
    dx=max(1,round(.02*height*dw/w)); dy=max(2,round(.068*height*dh/h))
    half=max(3,round(.045*height))
    if x-dx<0 or x+dx>=dw or u-half<0 or u+half>=w:
        return None
    col=np.median(depth[:,x-dx:x+dx+1],axis=1)
    rows=np.arange(max(dy,round((expected-.18*height)*dh/h)),
                   min(dh-dy,round((expected+.16*height)*dh/h)))
    near=col[rows+dy]; far=col[rows-dy]
    valid=np.isfinite(near)&np.isfinite(far)&(near>.32*distance)&(near<.78*distance)&(far>1.27*near)
    if not valid.any():
        return None
    merit=np.minimum(far/np.maximum(near,.001),2)-.12*abs(rows*h/dh-expected)/height
    row=rows[np.argmax(np.where(valid,merit,-np.inf))]; v=round(row*h/dh)
    radius=max(3,round(.07*height))
    if v-radius<0 or v+radius>=h:
        return None
    patch=gray[v-radius:v+radius+1,u-half:u+half+1].astype(float)
    strength=np.abs(patch[2:]-patch[:-2]).mean(1)
    peak=np.argmax(strength)
    if strength[peak]<5:
        return None
    return (u,v+1-radius+peak,float(col[row+dy]))


def observe(image, depth, hints, camera, K):
    """Independently match foreground evidence at two or more nearby people's shins."""
    import cv2
    if len(hints)<2:
        return None
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    groups=[]
    for ident,box,foot in hints:
        x,y,r,b=box; h=b-y; w=r-x
        if not .12*len(gray)<h<.55*len(gray) or b>.92*len(gray) or foot[2]<=.2:
            continue
        uv=geo.project(foot,K)
        if not (x-.12*w<=uv[0]<=r+.12*w and b+.07*h<uv[1]<b+.78*h):
            continue
        points=[_step(gray,depth,(x+r)/2+offset*w,b,h,foot[2]) for offset in (-.24,0,.24)]
        points=[p for p in points if p]
        if len(points)>=2:
            groups.append((ident,h,foot[2],points))
    if len(groups)<2:
        return None
    points=np.array([p for *_,values in groups for p in values])
    person_height=np.median([g[1] for g in groups])
    distance=np.median([g[2] for g in groups])
    x,y,z=points.T
    if not .6*person_height<np.ptp(x)<4.5*person_height:
        return None
    slope,offset=np.polyfit(x,y,1)
    if abs(slope)>.25 or max(abs(y-(slope*x+offset)))>.06*person_height:
        return None
    # Continue the common edge only while its depth and appearance stay coherent.
    ends=[points[x.argmin()].copy(),points[x.argmax()].copy()]
    near=float(np.median(z))
    for side,sign in enumerate((-1,1)):
        for _ in range(16):
            u=ends[side][0]+sign*.18*person_height
            expected=slope*u+offset
            p=_step(gray,depth,u,expected,person_height,distance)
            if not p or abs(p[1]-expected)>.075*person_height or abs(p[2]-near)>.17*near:
                break
            ends[side]=p
    edges=np.asarray(ends); u=edges[:,0]
    pixels=np.c_[u,slope*u+offset,np.ones(2)]
    rays=(pixels@np.linalg.inv(K).T)*[1,-1,-1]
    return dict(people={g[0] for g in groups},world=camera[:3,3]+near*rays@camera[:3,:3].T)


def geometry(samples, n_samples, cameras, intrinsics, boxes, floor):
    if len(samples)<max(3,.70*n_samples):
        return None
    frames=np.array([f for f,_ in samples]); length=len(cameras)
    if frames[0]>.18*length or frames[-1]<.80*length:
        return None
    counts={}
    for _,obs in samples:
        for ident in obs['people']:
            counts[ident]=counts.get(ident,0)+1
    people={i for i,n in counts.items() if n>=.6*len(samples)}
    if len(people)<2:
        return None
    edge=np.median([obs['world'] for _,obs in samples],axis=0)
    eye=np.median(cameras[frames,:3,3],axis=0)
    behind=edge[:,:2].mean(0)-eye[:2]; dist=np.linalg.norm(behind)
    heights=edge[:,2]-floor; width=np.linalg.norm(edge[1,:2]-edge[0,:2])
    if dist<.5 or not .8<width<7 or np.min(heights)<.2 or np.max(heights)>1.45:
        return None
    # A single low trapezoidal mass. Its near lower corners follow the edge inward.
    forward=behind/dist
    back=edge.copy();back[:,:2]+=forward*np.clip(.085*width,.12,.32)
    top=np.stack([edge[0],edge[1],back[1],back[0]])
    bottom=top.copy();bottom[:,2]=floor
    bottom[:,:2]=bottom[:,:2].mean(0)+.96*(bottom[:,:2]-bottom[:,:2].mean(0))
    verts=np.r_[bottom,top]
    if np.linalg.det(np.stack([bottom[1,:2]-bottom[0,:2],bottom[3,:2]-bottom[0,:2]]))<0:
        verts=np.r_[bottom[::-1],top[::-1]]
    # Validate the projected top each frame. It may cover the unobserved lower
    # legs of confirmed people, never another person's visible body.
    for f,cam in enumerate(cameras):
        cv=(verts-cam[:3,3])@cam[:3,:3]*[1,-1,-1]
        if cv[:,2].min()<=.15:
            return None
        uv=geo.project(cv,intrinsics[f]); left,right=uv[:,0].min(),uv[:,0].max()
        rim=geo.project((edge-cam[:3,3])@cam[:3,:3]*[1,-1,-1],intrinsics[f])
        if rim[1,0]-rim[0,0]<3:
            return None
        for ident,track in boxes.items():
            x,y,r,b=track[f]
            if not np.isfinite(x) or min(r,right)<=max(x,left):
                continue
            points=np.clip([x,r],left,right)
            border=np.interp(points,rim[:,0],rim[:,1]).min()
            if b-border>(.13 if ident in people else .08)*(b-y):
                return None
    center=(verts.min(0)+verts.max(0))*.5
    row=primitive('HULL','前景遮挡物',location=center.tolist(),size=np.ptp(verts,axis=0).tolist(),
                  color=[.47,.48,.47],vertices=(verts-center).tolist(),
                  faces=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    row['id']='foreground-ledge'
    return row,dict(kind='foreground_occluder',people=sorted(people),surface_samples=len(samples),
                    tested_samples=n_samples,floor_z=float(floor))
