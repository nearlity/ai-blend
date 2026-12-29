"""Fit static architectural proxies to separated views of an open framed structure."""
import numpy as np

try:
    from .blockout_spec import primitive
except ImportError:
    from blockout_spec import primitive


def _lines(image, known):
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:return gray,[]
    segments=lines[:,0]
    t=np.linspace(0.,1.,9)
    sample=segments[:,:2,None]+(segments[:,2:,None]-segments[:,:2,None])*t
    x=np.rint(sample[:,0]).astype(int).clip(0,gray.shape[1]-1)
    y=np.rint(sample[:,1]).astype(int).clip(0,gray.shape[0]-1)
    return gray,segments[known[y,x].mean(1)>=.75]



def _rafters(lines, gray):
    h,w = gray.shape
    for sign in (-1,1):
        candidates = []
        for x1,y1,x2,y2 in lines:
            if y1>y2:
                x1,y1,x2,y2=x2,y2,x1,y1
            dx,dy=x2-x1,y2-y1
            if y1>h*.075 or not h*.14<dy<h*.36 or not .36*dy<sign*dx<2.1*dy:
                continue
            candidates.append((x1-y1*dx/dy, x2, y2))
        # Opposite edges of a single rafter intersect the crop a few pixels apart.
        distinct=[]
        for row in sorted(candidates):
            if not distinct or row[0]-distinct[-1][0]>w*.024:
                distinct.append(row)
        if len(distinct)<5 or distinct[-1][0]-distinct[0][0]<w*.36:
            continue
        top,base,bottom=np.asarray(distinct).T
        line=np.polyfit(base,bottom,1)
        inliers=np.abs(np.polyval(line,base)-bottom)<h*.035
        if inliers.sum()>=5 and np.ptp(top[inliers])>w*.35:
            return [(float(x),float(u),float(v)) for x,u,v in np.asarray(distinct)[inliers]]
    return []


def _posts(lines,gray,depth,known):
    h,w=gray.shape
    vertical=[]
    for x1,y1,x2,y2 in lines:
        if y1>y2:
            x1,y1,x2,y2=x2,y2,x1,y1
        if y2-y1>h*.25 and abs(x2-x1)<(y2-y1)*.11:
            slope=(x2-x1)/(y2-y1)
            vertical.append((x1-y1*slope,slope,y1,y2))
    matches=[]
    for a in vertical:
        for b in vertical:
            y0,y1=max(a[2],b[2]),min(a[3],b[3])
            if y1-y0<h*.23 or abs(a[1]-b[1])>.09:
                continue
            y=np.linspace(y0,y1,13).astype(int)
            xa=a[0]+a[1]*y
            xb=b[0]+b[1]*y
            thickness=np.median(xb-xa)
            if not w*.008<thickness<w*.105:
                continue
            x=np.rint((xa+xb)/2).astype(int)
            left=np.rint(xa-2).astype(int)
            right=np.rint(xb+2).astype(int)
            usable=(left>=0)&(right<w)
            if usable.sum()<8:
                continue
            y,x,left,right=(v[usable] for v in (y,x,left,right))
            contrast=(gray[y,left].astype(float)+gray[y,right])/2-gray[y,x]
            valid=(contrast>10)&known[y,x]
            if valid.sum()<8:
                continue
            distance=float(np.median(depth[y[valid],x[valid]]))
            if not np.isfinite(distance) or distance<=0:
                continue
            matches.append((float(np.median(contrast[valid])*(y1-y0)),a,b,y0,y1,distance))
    selected=[]
    for score,a,b,y0,y1,distance in sorted(matches,key=lambda m:-m[0]):
        x=(a[0]+b[0]+(a[1]+b[1])*h/2)/2
        width=b[0]-a[0]+(b[1]-a[1])*h/2
        if all(abs(x-c)>(width+span)*.55 for c,span,*_ in selected):
            selected.append((x,width,a,b,y0,y1,distance))
    return selected


def _facade(image, known, depth):
    """Look for two rows of shadowed openings, excluding foreground colour and depth breaks."""
    import cv2
    h,w=known.shape
    blue,green,red=cv2.split(image.astype(float))
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    surround=cv2.dilate(cv2.medianBlur(gray,3),np.ones((9,17),np.uint8))
    dark=(gray.astype(float)<surround.astype(float)-18)&(red<blue+5)&(green<blue+10)&known
    dark=cv2.morphologyEx(dark.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((3,2),np.uint8))
    openings=[]
    for x,y,bw,bh,n in cv2.connectedComponentsWithStats(dark)[2][1:]:
        if w*.012<bw<w*.14 and h*.065<bh<h*.29 and 1<y<h*.65 and n/(bw*bh)>.42 and bh/bw>.6:
            z=depth[y:y+bh,x:x+bw][dark[y:y+bh,x:x+bw].astype(bool)]
            if z.size:openings.append((x,y,bw,bh,float(np.median(z))))
    for first in openings:
        x,y,bw,bh,d=first
        group=[a for a in openings if .74*d<a[4]<1.32*d and abs(a[0]-x)<w*.58]
        top=[a for a in group if abs(a[1]-y)<bh*.5]
        bottom=[a for a in group if bh*1.2<a[1]-y<bh*3.8]
        if len(top)<2 or len(bottom)<2:
            continue
        if np.ptp([a[0] for a in top])<w*.10 or np.ptp([a[0] for a in bottom])<w*.045:
            continue
        return top,bottom
    return None


def _mesh(name, solids, color):
    vertices=[];faces=[]
    for front,back in solids:
        n=len(front);start=len(vertices)
        vertices.extend(front);vertices.extend(back)
        faces.extend([[start+i for i in reversed(range(n))],[start+n+i for i in range(n)]])
        for i in range(n):
            j=(i+1)%n
            faces.append([start+i,start+j,start+j+n,start+i+n])
    v=np.asarray(vertices);center=v.mean(axis=0)
    return primitive('HULL',name,location=center.tolist(),vertices=(v-center).tolist(),faces=faces,color=color)


def _meshes(name, solids, color):
    # Each solid remains closed. Split long facades at solid boundaries so
    # every editable object fits the whitebox schema's 128-vertex limit.
    group=[]
    vertices=0
    for pair in solids:
        size=sum(len(side) for side in pair)
        if vertices+size>128 and group:
            yield _mesh(name,group,color)
            group=[]
            vertices=0
        group.append(pair)
        vertices+=size
    if group:
        yield _mesh(name,group,color)


def wall_sections(left,right,eave,base,windows):
    """Split the facade at window boundaries and omit the measured apertures."""
    rects=[]
    for x,y,w,h,_ in windows:
        x0,x1=max(x,left),min(x+w,right)
        y0,y1=max(y,eave),min(y+h,base)
        if x1>x0+1 and y1>y0+1:rects.append((x0,y0,x1,y1))
    xs=sorted({left,right,*[a for r in rects for a in (r[0],r[2])]})
    ys=sorted({eave,base,*[a for r in rects for a in (r[1],r[3])]})
    result=[]
    for y0,y1 in zip(ys,ys[1:]):
        run=None
        for x0,x1 in zip(xs,xs[1:]):
            x,y=(x0+x1)/2,(y0+y1)/2
            gap=any(a<x<c and b<y<d for a,b,c,d in rects)
            if not gap and run is None:run=x0
            if run is not None and (gap or x1==right):
                end=x0 if gap else x1
                result.append([(run,y0),(end,y0),(end,y1),(run,y1)])
                run=None
    return result


def fit(samples, cameras, matrices, floor, actor_far, video, cancel=lambda:None):
    """Use static scene space throughout. Restrict fusion to observed rotating views."""
    import cv2
    if len(samples)<3 or np.ptp(cameras[:,:3,3],axis=0).max()>.35:
        return [],{}
    views=cameras[[s[0] for s in samples],:3,2]
    sweep=np.min(views@views.T)<=np.cos(np.radians(12))
    # On a stationary view, require corresponding upper/lower window groups
    # at two separate times before spending time on line detection.
    if not sweep:
        visible=[]
        for i in np.unique(np.linspace(0,len(samples)-1,min(6,len(samples))).astype(int)):
            f,im,z,mask=samples[i]
            if mask.mean()<.35:continue
            group=_facade(im,mask,z)
            if group:visible.append((samples[i],np.median([v[:2] for v in group[0]],axis=0)))
        if len(visible)<2:return [],{}
        samples=[a for a,center in visible if sum(np.linalg.norm(center-c)<.10*a[2].shape[1] for _,c in visible)>1]
        if len(samples)<2:return [],{}
    H,W=samples[0][2].shape
    found=[]
    # Very narrow slats disappear when the depth grid is resampled. Detect
    # line segments in the original RGB frames, then map them to the depth grid.
    capture=cv2.VideoCapture(str(video))
    try:
        for f,image,z,mask in samples:
            cancel()
            if mask.mean()<.35:continue
            capture.set(cv2.CAP_PROP_POS_FRAMES,f)
            ok,full=capture.read()
            if not ok:continue
            full=cv2.resize(full,(W*2,H*2),interpolation=cv2.INTER_AREA)
            doubled=cv2.resize(mask.astype('uint8'),(W*2,H*2),interpolation=cv2.INTER_NEAREST)
            detail,lines=_lines(full,doubled)
            lines=[np.asarray(line)/2 for line in lines]
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            ribs=_rafters(lines,gray)
            found.append((f,image,z,mask,gray,lines,ribs))
    finally:capture.release()
    canopies=[v for v in found if v[-1]]
    fc=None
    if canopies and sweep:
        fc,image,z,mask,gray,lines,ribs=max(canopies,key=lambda v:len(v[-1]))
    # A second, substantially different view must independently show an occupied facade.
    house=None
    for f,im,dep,known,g,ls,rr in found:
        if fc is not None and cameras[fc,:3,2]@cameras[f,:3,2]>np.cos(np.radians(8)):continue
        windows=_facade(im,known,dep)
        if windows and (house is None or len(windows[0])+len(windows[1])>house[0]):
            house=(len(windows[0])+len(windows[1]),f,dep,windows)
    if house is None or (fc is None and sweep):return [],{}
    def world(frame,u,v,d):
        K=matrices[frame] if matrices.ndim==3 else matrices
        ray=np.linalg.solve(K,[u,v,1.])*[1,-1,-1]
        return cameras[frame,:3,3]+cameras[frame,:3,:3]@ray*d
    def plate(frame,polygon,d,thickness):
        face=np.asarray([world(frame,x,y,d) for x,y in polygon])
        return face,face-cameras[frame,:3,2]*thickness
    rows=[]
    _,fh,dh,(top,bottom)=house
    windows=top+bottom
    d=max(float(np.median([a[4] for a in windows])),float(actor_far)+.5)
    left=min(a[0] for a in windows);right=max(a[0]+a[2] for a in windows)
    span=right-left
    left-=span*.52;right+=span*.48
    eave=np.mean([np.median([y+h for x,y,w,h,z in top]),np.median([a[1] for a in bottom])])
    ridge=float(np.median([y-h*.95 for x,y,w,h,z in top]))
    base=float(np.median([y+h*1.65 for x,y,w,h,z in bottom]))
    thickness=span/matrices.reshape(-1,3,3)[0,0,0]*d*.06
    if fc is None:
        # Two agreeing window rows identify a facade. A static view on its
        # own does not locate a roof behind the upper windows.
        eave=ridge
    wall=[]
    for polygon in wall_sections(left,right,eave,base,windows):
        panel=plate(fh,polygon,d,thickness)
        if polygon[2][1]==base:
            for side in panel:side[2:,2]=np.minimum(side[2:,2],floor-.04)
        wall.append(panel)
    rows.extend(_meshes('房屋墙体',wall,[.57,.55,.51]))
    # Upper apertures sit on the roof slope. Build the front plane with real
    # cutouts and separate eaves and dormer reveals at their sampled outlines.
    near=d-.04
    roof_depth=max(thickness*2, (eave-ridge)*d/matrices.reshape(-1,3,3)[0,1,1]*.65)
    def surface(u,v):
        fraction=np.clip((eave-v)/max(eave-ridge,1),0.,1.)
        return world(fh,u,v,near+roof_depth*fraction)
    def roof_piece(uv):
        front=np.asarray([surface(x,y) for x,y in uv])
        return front,front-cameras[fh,:3,2]*.16
    roof=[]
    for section in (wall_sections(left-2,right+2,ridge,eave+1,top) if fc is not None else []):
        # Narrow the upper edge of the hip roof towards its ridge.
        line=[]
        for x,y in section:
            t=np.clip((eave-y)/max(1,eave-ridge),0.,1.)
            line.append((np.clip(x,left-2+t*span*.17,right+2-t*span*.29),y))
        if np.ptp(np.asarray(line)[:,0])>1:roof.append(roof_piece(line))
    if roof:rows.extend(_meshes('坡屋顶',roof,[.37,.38,.38]))
    rows.extend(_meshes('屋檐',[plate(fh,[(left-2,eave),(right+2,eave),(right+2,eave+2),(left-2,eave+2)],near-.04,.18)],[.37,.36,.34]))
    reveals=[]
    trims=[]
    for x,y,bw,bh,zwin in windows:
        if y>=base or y+bh<=ridge:continue
        t=max(.65,min(2.0,bw*.10))
        dwin=near+roof_depth*np.clip((eave-(y+bh/2))/max(eave-ridge,1),0,1)
        for x0,y0,x1,y1 in ((x-t,y-t,x,y+bh),(x+bw,y-t,x+bw+t,y+bh),(x-t,y-t,x+bw+t,y),(x-t,y+bh,x+bw+t,y+bh+t)):
            reveals.append(plate(fh,[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],dwin-.05,max(.10,thickness)))
        if fc is not None and (x,y,bw,bh,zwin) in top:
            trims.append(plate(fh,[(x-t*2,y),(x+bw*.42,y-t*2.4),(x+bw+t*2,y),
                                   (x+bw+t*2,y+t),(x-t*2,y+t)],dwin-.07,.16))
    if reveals:rows.extend(_meshes('窗洞与窗框',reveals,[.41,.41,.39]))
    if trims:rows.extend(_meshes('老虎窗檐',trims,[.35,.36,.35]))
    openings=[(x,y,w,h) for x,y,w,h,_ in windows if y+h>ridge and y<base]
    if fc is None:
        return rows,dict(facade_frame=fh,openings=len(openings),dormers=len(trims),rafters=0,posts=0)
    # The roof slats converge in perspective. Lift their front edges using
    # observed rays, keeping the eaves at the depth measured on the beams.
    ribs=ribs[:14]
    base=np.array([(u,v) for _,u,v in ribs])
    p=np.polyfit(base[:,0],base[:,1],1)
    zrow=np.clip(np.rint(base[:,1]+2).astype(int),0,H-1)
    zcol=np.clip(np.rint(base[:,0]).astype(int),0,W-1)
    roof_d=float(np.median(z[zrow,zcol]))
    if not np.isfinite(roof_d) or roof_d<=.1:return [],{}
    thickness=max(1.,W*.0045)
    bars=[]
    for x,u,v in ribs:
        top_y=-H*.06
        tip=x+(u-x)*top_y/v
        bars.append(plate(fc,[(tip-thickness,top_y),(tip+thickness,top_y),
                              (u+thickness,v+1),(u-thickness,v+1)],roof_d,.10))
    rows.extend(_meshes('棚顶椽条',bars,[.41,.42,.42]))
    u0=max(-W*.20,min(base[:,0])-W*.16);u1=min(W*1.12,max(base[:,0])+W*.12)
    y0,y1=np.polyval(p,[u0,u1])
    beam=plate(fc,[(u0,y0),(u1,y1),(u1,y1+H*.044),(u0,y0+H*.044)],roof_d,.18)
    rows.extend(_meshes('棚顶横梁',[beam],[.38,.39,.39]))
    chosen=[];posts=[]
    for f,im,dep,known,g,ls,_ in sorted(found,key=lambda v:-v[3].mean()):
        for x,width,a,b,y0,y1,pd in _posts(ls,g,dep,known):
            u=(a[0]+b[0]+(a[1]+b[1])*H/2)/2
            point=world(f,u,H/2,pd)
            azimuth=np.arctan2(point[0]-cameras[f,0,3],point[1]-cameras[f,1,3])
            if any(abs(np.sin(azimuth-previous))<.024 for previous in chosen):continue
            chosen.append(azimuth)
            upper= float(np.polyval(p,u)+H*.035) if f==fc and y0>H*.12 else min(0.,y0-H*.25)
            lower=min(H*1.35,y1+H*.16)
            ob=plate(f,[(a[0]+a[1]*upper,upper),(b[0]+b[1]*upper,upper),
                        (b[0]+b[1]*lower,lower),(a[0]+a[1]*lower,lower)],pd,max(.09,width/matrices.reshape(-1,3,3)[0,0,0]*pd))
            for side in ob:side[2:,2]=np.minimum(side[2:,2],floor-.03)
            posts.append(ob)
            if len(posts)==12:break
        if len(posts)==12:break
    if posts:rows.extend(_meshes('棚柱',posts,[.39,.40,.40]))
    return rows,dict(facade_frame=fh,canopy_frame=fc,openings=len(openings),dormers=len(trims),rafters=len(bars),posts=len(posts))
