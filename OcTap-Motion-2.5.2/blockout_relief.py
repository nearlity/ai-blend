"""Recover a framed wall feature or irregular dark surfaces from background evidence."""
import numpy as np

try:
    from .blockout_structure import _meshes
except ImportError:
    from blockout_structure import _meshes


def _framed_panel(image, mask):
    import cv2
    h,w=mask.shape
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    lines=cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    lines=lines[:,0]
    dx,dy=(lines[:,2:]-lines[:,:2]).T
    vertical=lines[(abs(dx)<.07*abs(dy)) & (abs(dy)>h*.29)]
    horizontal=lines[(abs(dy)<.07*abs(dx)) & (abs(dx)>w*.17)]
    candidates=[]
    for x,y,xx,yy in vertical:
        right=int(round((x+xx)/2))
        if right<.25*w or right>.85*w:
            continue
        for a,b,c,d in horizontal:
            left=int(round(min(a,c)))
            bottom=int(round((b+d)/2))
            if abs(max(a,c)-right)>w*.021 or not .28*h<bottom<.88*h:
                continue
            if abs(max(y,yy)-bottom)>.055*h:
                continue
            top=max(0,int(round(min(y,yy))))
            if bottom-top<.3*h or bottom<6 or right-left<.19*w or right+7>=w:
                continue
            # Frame meets a visibly flatter, lighter wall both right and below.
            sy=np.arange(top+3,bottom-4)
            sx=np.arange(left+4,right-4)
            if not len(sy) or not len(sx) or bottom+6>=h:
                continue
            border=np.min(gray[sy,right-5:right+2],axis=1)
            wall=gray[sy,right+3:right+7].mean(1)
            under=gray[bottom+3:bottom+7,sx].mean(0)
            rim=np.min(gray[bottom-4:bottom+2,sx],axis=0)
            if np.mean(wall-border>18)<.75 or np.mean(under-rim>16)<.7 or np.std(wall)>17 or np.std(under)>20:
                continue
            inside=image[top+3:bottom-5,left+3:right-5]
            if not inside.size:
                continue
            colors=inside.astype(float)
            if np.mean(np.ptp(colors,axis=2)>13)<.50 or np.ptp(np.percentile(colors,[7,93]))<24:
                continue
            # Enough structure must be visible outside the object tracks.
            support=mask[top:bottom,left:right].mean()
            if support<.17:
                continue
            # At a foreground shoulder only a portion of the lower edge is visible.
            # Recover the observable panel extent from its upper rows.
            ym=top+max(4,int((bottom-top)*.55))
            upper=image[top+2:ym].astype(float)
            center_color=np.median(upper[:,left+3:right-4],axis=(0,1))
            visible=(np.max(abs(upper-center_color),axis=2)<30) & (np.ptp(upper,axis=2)>13)
            for u in range(left-1,0,-1):
                if not np.any(visible[:,max(0,u-2):u+1].mean(0)>.42):
                    break
                left=u
            candidates.append(((right-left)*(bottom-top)*support,(left,top,right,bottom)))

    return max(candidates)[1] if candidates else None


def mask_graphics(samples):
    """Remove fixed, high-contrast edge lettering from dark-scene measurements."""
    import cv2
    if len(samples)<3:
        return samples
    gray=np.array([cv2.cvtColor(row[1],cv2.COLOR_BGR2GRAY) for row in samples])
    _,h,w=gray.shape
    center=gray[:,int(h*.12):int(h*.87),int(w*.13):int(w*.87)]
    if np.percentile(center,72)>29:
        return samples
    persistent=(np.mean(gray>93,axis=0)>.74).astype('uint8')
    r=max(2,round(w*.014))
    # Connect letters on the same baseline without joining distant highlights.
    words=cv2.dilate(persistent,np.ones((3,r*2+1),'uint8'))
    cnt,labels,stats,_=cv2.connectedComponentsWithStats(words)
    keep=np.ones((h,w),bool)
    for x,y,bw,bh,area in stats[1:]:
        if bh>h*.22 or bw<max(w*.055,bh*1.35):
            continue
        if y<h*.35 or y+bh>h*.72:
            keep[max(0,y-2):min(h,y+bh+2),max(0,x-2):min(w,x+bw+2)]=False
    if keep.all():
        return samples
    return [(f,img,d,known & keep) for f,img,d,known in samples]


def fit(samples,cameras,matrices,far,floor,visible_masks=None,neighbors=None):
    import cv2
    if len(samples)<2:return [],{}
    h,w=samples[0][3].shape
    surface_samples=samples
    samples=[samples[i] for i in np.unique(np.linspace(0,len(samples)-1,min(7,len(samples))).astype(int))]
    panels=[]
    for t,img,depth,mask in samples:
        panel=_framed_panel(img,mask)
        if panel:panels.append((t,depth,panel))
    for t,depth,panel in panels:
        x,y,xx,yy=panel
        if not any(abs(xx-p[2])<.06*w and abs(yy-p[3])<.065*h and f!=t for f,z,p in panels):
            continue
        K=matrices[t] if matrices.ndim==3 else matrices
        inv=np.linalg.inv(K);cam=cameras[t]
        z=max(.8,far+.40,float(np.nanmedian(depth[y:yy,x:xx])))
        if not np.isfinite(z):continue
        def slab(rect,d,thick):
            x0,y0,x1,y1=rect
            q=np.array([[x0,y0,1],[x1,y0,1],[x1,y1,1],[x0,y1,1]])
            front=(q@inv.T * [d,-d,-d])@cam[:3,:3].T+cam[:3,3]
            return front,front-cam[:3,2]*thick
        # If the upper edge crosses the crop, carry it past the frame. The
        # neighbouring shot need not share this wall or its perspective.
        if y < .055*h:y=-.07*h
        margin=max(1.4,min((xx-x)*.045,(yy-y)*.045))
        objects=list(_meshes('背景墙',[slab((-w,-h,w*2,h*2),z+.007*z,.012*z)],[.54,.55,.56]))
        objects.extend(_meshes('墙面画框',[slab((x,y,xx,yy),z,.005*z)],[.22,.23,.24]))
        objects.extend(_meshes('画框内板',[slab((x+margin,y+margin,xx-margin,yy-margin),z-.002*z,.002*z)],[.36,.41,.42]))
        return objects,dict(panel_frame=int(t),panel_pixels=list(map(int,panel)),confirmed_frames=[r[0] for r in panels])
    try:from . import blockout_rock
    except ImportError:import blockout_rock
    rocks, evidence = blockout_rock.fit(samples,cameras,matrices,far,visible_masks,surface_samples=surface_samples,neighbors=neighbors)
    if rocks:
        return rocks,evidence
    return _depth_relief(samples,cameras,matrices,far,h,w)


def _depth_relief(samples,cameras,matrices,far,h,w):
    import cv2
    # In low light, retain the broad surfaces actually measured by the depth
    # model. Disjoint faces outside the actor mask avoid bridging silhouettes.
    def dark_view(row):
        _,img,depth,known=row
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        center=gray[int(.1*h):int(.92*h),int(.12*w):int(.88*w)]
        if np.percentile(center,72)>25 or not 13<np.percentile(center,94)<84:
            return False
        z=depth[known & np.isfinite(depth) & (depth>.10)]
        # In underexposed video depth may have only a few percent of
        # range. Keep that relief shallow and require actual background edges.
        if len(z)<=.08*h*w or np.percentile(z,90)<1.012*np.percentile(z,10):
            return False
        bright=np.clip(np.sqrt(gray.astype(float)/255.)*255.,0,255).astype('uint8')
        edges=cv2.Canny(bright,26,64)
        interior=known & (gray>3) & (gray<96)
        return np.sum((edges>0)&interior)>.0055*w*h
    dark=[s for s in samples if dark_view(s)]
    if len(dark)<max(2,len(samples)*.55):return [],{}
    t,img,depth,known=max(dark,key=lambda row:row[3].sum())
    K=matrices[t] if matrices.ndim==3 else matrices;inv=np.linalg.inv(K);cam=cameras[t]
    from scipy.ndimage import gaussian_filter
    try:from .blockout_spec import primitive
    except ImportError:from blockout_spec import primitive
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    valid=known & np.isfinite(depth) & (depth>.10) & (gray>5) & (gray<100)
    if valid.mean()<.09:
        return [],{}
    near,pivot,back=np.percentile(depth[valid],[8,50,94])
    if back<=near:return [],{}
    base=max(far+.8,pivot,.9)
    step=max(8,round(w/23))
    # Adjacent facets share vertices. Where the actor occludes a surface, the
    # mesh recedes to its background depth, without using any actor samples.
    weight=gaussian_filter(valid.astype(float),step*.47)
    accum=gaussian_filter(np.where(valid,np.clip(depth,near,back),0.),step*.47)
    measured=accum/np.maximum(weight,1e-6)
    trust=np.clip(weight/.40,0,1)
    field=measured*trust+back*(1-trust)
    u=np.linspace(-.09*w,1.09*w,max(4,round(w/step)+3))
    v=np.linspace(-.14*h,1.14*h,max(4,round(h/step)+3))
    xx,yy=np.meshgrid(u,v)
    xn=np.rint(xx).astype(int).clip(0,w-1);yn=np.rint(yy).astype(int).clip(0,h-1)
    count=int(np.sum(weight[yn,xn]>.40))
    if count<max(8,.15*xn.size):return [],{}
    distances=base+(field[yn,xn]-near)/(back-near)*min(base*.45,back-near)
    uv=np.stack([xx,yy,np.ones_like(xx)],axis=-1)
    pts=((uv@inv.T)*[1,-1,-1]*distances[:,:,None])@cam[:3,:3].T+cam[:3,3]
    rows=[]
    for first in range(0,len(v)-1,3):
        tile=pts[first:first+4]
        vertices=tile.reshape(-1,3)
        stride=len(u)
        faces=[]
        for j in range(len(tile)-1):
            for i in range(stride-1):
                n=j*stride+i
                faces.extend(([n,n+stride,n+1],[n+1,n+stride,n+stride+1]))
        center=vertices.mean(0)
        rows.append(primitive('HULL','暗部地形轮廓',location=center.tolist(),vertices=(vertices-center).tolist(),
                              faces=faces,color=[.31,.32,.31]))
    return rows,dict(relief_frame=int(t),measured_points=count,confirmed_frames=[s[0] for s in dark])
