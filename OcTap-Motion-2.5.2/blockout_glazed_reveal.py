"""Measure complete glazed pockets below a repeated row of interior lights."""
import numpy as np


def _caps(gray):
    import cv2
    h,w=gray.shape
    threshold=max(90.,float(np.quantile(gray,.89)))
    mask=(gray>threshold).astype(np.uint8)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    lamps=[]
    for c in contours:
        x,y,bw,bh=cv2.boundingRect(c)
        if not (.013*w<=bw<=.22*w and .12*h<y<.75*h and 1<=bh<.075*h and 3.2<=bw/bh<=35):continue
        if cv2.contourArea(c)+bw<.60*bw*bh:continue
        lamps.append((x,y,bw,bh))
    if not lamps:return []
    rows=[[v for v in lamps if abs(v[1]-r[1])<=max(2,.04*h) and .4<r[2]/v[2]<2.5] for r in lamps]
    row=max(rows,key=lambda a:(len(a),np.ptp([x[0] for x in a])))
    if len(row)<3 or np.ptp([r[0] for r in row])<.32*w:return []
    return sorted(row)


def _boundaries(gray,known,cap):
    import cv2
    from scipy.signal import find_peaks
    h,w=gray.shape;x,y,bw,bh=cap;cx=x+(bw-1)/2
    dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)/8.
    dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)/8.
    y0=int(y+max(bh+2,.09*h));y1=min(h,round(y+.34*h))
    if y1-y0<6:return None
    def side(sign):
        xx=np.arange(max(2,int(cx-1.75*bw)),min(w-2,int(cx+1.75*bw)+1))
        xx=xx[(sign*(xx-cx)>.62*bw)&(sign*(xx-cx)<1.65*bw)]
        if not len(xx):return None
        score=np.maximum(sign*dx[y0:y1,xx],0)*known[y0:y1,xx]
        weights=np.mean(np.minimum(24,score),axis=0)
        options=[]
        for j in np.argsort(weights)[::-1]:
            if weights[j]<3. or np.mean(score[:,j]>2.)<.30:continue
            if any(abs(int(xx[j])-v[0])<2 for v in options):continue
            options.append((int(xx[j]),float(weights[j])))
        return options[:4]
    pairs=[]
    for left in side(-1) or []:
        for right in side(1) or []:
            l,r=left[0],right[0];width=r-l
            if abs((r+l)/2-cx)>.095*width or not .035*w<=width<=.27*w:continue
            rank=np.sqrt(left[1]*right[1])/(1+7*abs((r+l)/2-cx)/width)
            pairs.append((rank,left,right))
    if not pairs:return None
    _,left,right=max(pairs,key=lambda row:row[0])
    l,r=left[0],right[0];width=r-l
    x0,x1=int(l+.18*width),int(r-.18*width)+1
    ys=np.arange(int(y+.22*h),min(h-2,int(y+.70*h)))
    if len(ys)<4:return None
    base=np.mean(np.clip(dy[ys,x0:x1],0,26)*known[ys,x0:x1],axis=1)
    # A lower glass seal has dark interior above a distinct light sill;
    # a screen banner across the middle of the glass can also have a bright edge.
    candidates=[]
    for yi in find_peaks(base,height=3.,distance=max(2,round(.05*h)))[0]:
        bot=int(ys[yi])
        if not .60< (bot-y)/width <2.15:continue
        if min(np.mean(known[y0:bot,l]),np.mean(known[y0:bot,r]))<.40:continue
        above=gray[max(y0,bot-round(.09*h)):bot-1,x0:x1]
        below=gray[bot+1:min(h,bot+max(3,round(.07*h))),x0:x1]
        if not above.size or not below.size:continue
        if np.median(below)-np.median(above)<8:continue
        if np.mean(dy[bot,x0:x1]>2)<.48:continue
        # Jamb edges are present near both lower corners, then turn into the sill.
        a=max(y0,bot-round(.15*h));b=max(y0+1,bot-1)
        if a>=b:continue
        tips=[]
        for pos,sign in ((l,-1),(r,1)):
            # Both jambs stop at a real sill. An advertisement or a seated
            # passenger may have a horizontal edge inside continuous jambs.
            strip=sign*dx[:,max(0,pos-3):pos+4]
            before=np.median(np.maximum(0.,strip[max(y0,bot-6):bot-1].max(1)))
            after=np.median(np.maximum(0.,strip[bot+1:min(h,bot+6)].max(1)))
            tips.append(before>=4. and after<=max(2.5,.62*before))
        if not all(tips):continue
        candidates.append((bot,float(base[yi])))
    if not candidates:return None
    bot,bs=max(candidates,key=lambda q:q[1])
    return dict(bbox=[float(l),float(y),float(r),float(bot)],cap=list(map(int,cap)),score=[round(left[1],3),round(right[1],3),round(bs,3)])


def detect(image,known):
    import cv2
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return [edge for cap in _caps(gray) if (edge:=_boundaries(gray,known,cap)) is not None]

def _depth_support(row,sample):
    _,_,depth,mask=sample
    if depth is None:return False
    l,top,r,bottom=np.round(row['bbox']).astype(int)
    ys=slice(round(top+.16*(bottom-top)),round(top+.78*(bottom-top)))
    sides=[min(depth.shape[1]-1,max(0,l-1)),min(depth.shape[1]-1,max(0,r+1))]
    visible=np.mean(mask[ys,sides],axis=0)
    if visible.max()<.42:return False
    depths=np.nanmedian(depth[ys,sides],axis=0)
    return bool(np.isfinite(depths).all() and min(depths)>.05 and max(depths)<1.26*min(depths))


def _shape(row):
    l,y,r,b=row['bbox']
    return np.array([.5*(l+r),y,r-l,b-y])


def measure(samples,t,video,cancel):
    """A source-observed completed opening at the reference camera, rechecked nearby."""
    import cv2
    source=next((s for s in samples if s[0]==t),None)
    if source is None or not video:return []
    _,image,depth,known=source
    h,w=known.shape
    current=detect(image,np.ones_like(known))
    if not current:return []
    witnesses=[]
    for other in samples:
        f,im,z,mask=other
        if f==t or abs(f-t)>20:continue
        for hit in detect(im,np.ones_like(mask)):
            witnesses.append((f,hit,_depth_support(hit,other)))
    cap=cv2.VideoCapture(str(video))
    try:
        stop=round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for f in (t-2,t+2):
            if f<0 or f>=stop:continue
            cancel();cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read()
            if not ok:continue
            for hit in detect(cv2.resize(im,(w,h)),np.ones((h,w),bool)):witnesses.append((f,hit,False))
    finally:cap.release()
    out=[]
    for row in current:
        a=_shape(row);hits=[]
        for frame,obs,has_depth in witnesses:
            b=_shape(obs)
            if abs(b[0]-a[0])<=min(.90*a[2],.12*w) and abs(b[1]-a[1])<.07*h and np.max(abs(b[2:]/a[2:]-1))<.19:
                hits.append((frame,has_depth))
        if not hits or not (_depth_support(row,source) or any(ok for _,ok in hits)):continue
        row=dict(row,source_frame=int(t),neighbor_frames=sorted({int(f) for f,_ in hits}))
        # The lower seal and both side jambs supply an actual measured opening.
        # Estimate the corner radius from the silhouette near both lower corners.
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)/8
        l,y,r,bot=np.round(row['bbox']).astype(int)
        widths=[]
        for x,sign in ((l,-1),(r,1)):
            mid=round(y+.38*(bot-y));end=round(y+.68*(bot-y));limit=max(3,round((r-l)*.13))
            stem=np.median(sign*dx[mid:end],axis=0)
            ii=x+sign*np.arange(1,limit+1);ii=np.clip(ii,1,w-2)
            lips=-stem[ii]
            if lips.max()>=2.2:widths.append(1+int(np.argmax(lips)))
        row['rim_px']=float(np.median(widths)) if widths else 1.
        dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)/8
        radii=[]
        for x,sign in ((l,1),(r,-1)):
            hmax=max(3,round(min(bot-y,r-l)*.27))
            for dr in range(1,hmax):
                xx=x+dr*sign
                v=dy[bot-hmax:bot+2,xx]
                if len(v)<3 or np.max(v)<5:continue
                up=hmax-int(np.argmax(v))
                if 1<=up<hmax:
                    rr=dr+up+np.sqrt(2*dr*up)
                    if 2<=rr<=hmax*1.65:radii.append(rr)
        row['corner_px']=float(np.median(radii)) if len(radii)>=3 else 0.
        out.append(row)
    return out


def polygons(measured):
    l,t,r,b=measured['bbox'];rad=min(measured['corner_px'],.28*min(b-t,r-l))
    rim=np.clip(measured['rim_px'],.7,.10*min(b-t,r-l))
    def profile(pad):
        X,Y,R,B=l-pad,t-pad,r+pad,b+pad
        k=max(.5,rad+pad)
        pts=[]
        for cx,cy,start in ((X+k,Y+k,180),(R-k,Y+k,270),(R-k,B-k,0),(X+k,B-k,90)):
            for a in np.radians([start,start+45,start+90]):
                pts.append((cx+k*np.cos(a),cy+k*np.sin(a)))
        return pts
    inner=profile(0);outer=profile(rim)
    bands=[[outer[i],outer[(i+1)%len(outer)],inner[(i+1)%len(inner)],inner[i]] for i in range(len(outer))]
    return inner,bands,float(rim)
