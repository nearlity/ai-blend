"""A moving wrist, a persistent narrow shaft and a trailing fabric silhouette."""
import numpy as np


def _background(images):
    import cv2
    if len(images)<10:
        return {}
    mid = list(images)[len(images)//2]
    ref = cv2.cvtColor(images[mid],cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(ref,160,.01,8)
    if pts is None or len(pts)<24:
        return {}
    transforms = {}
    for t,im in images.items():
        gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        xy,ok,err = cv2.calcOpticalFlowPyrLK(ref,gray,pts,None,winSize=(21,21),maxLevel=3)
        if xy is None:
            continue
        keep = (ok[:,0]>0)&(err[:,0]<16)
        if keep.sum()<15:
            continue
        fit,agree = cv2.estimateAffinePartial2D(xy[keep],pts[keep],ransacReprojThreshold=2.)
        if (fit is not None and agree.sum()>.40*keep.sum() and .88<np.linalg.det(fit[:,:2])<1.12
                and np.max(np.abs(fit[:,2]))<.22*ref.shape[1]):
            transforms[t] = fit
    if len(transforms)<.65*len(images):
        return {}
    sample = list(transforms)[::max(1,round(len(transforms)/24))]
    size = ref.shape[::-1]
    bg = np.median([cv2.warpAffine(images[i],transforms[i],size,borderMode=cv2.BORDER_REFLECT)
                    for i in sample],axis=0).astype('uint8')
    return {t:cv2.warpAffine(bg,m,size,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            for t,m in transforms.items()}


def _cloth(image,background):
    import cv2
    diff = image.astype('f')-background
    score = np.maximum(np.max(np.abs(diff),axis=2),np.ptp(diff,axis=2))
    mask = np.uint8(score>55)
    kernel = np.ones((3,3),'uint8')
    return cv2.morphologyEx(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel),cv2.MORPH_OPEN,kernel)


def _shaft(gray,start,vector):
    """Measure either polarity against both flanks. An ordinary silhouette has just one flank."""
    length = np.linalg.norm(vector)
    if not 10<=length<=max(gray.shape)*2:
        return 0.
    along = vector/length
    side = np.array([-along[1],along[0]])
    xy = start+along*np.arange(1.,length*.60)[:,None]
    pts = np.rint(xy[None,:,:]+side*np.arange(-5,6)[:,None,None]).astype(int)
    line = gray[pts[:,:,1].clip(0,len(gray)-1),pts[:,:,0].clip(0,gray.shape[1]-1)].astype('f')
    dark = np.minimum(line[:-6]-line[3:-3],line[6:]-line[3:-3])
    light = np.minimum(line[3:-3]-line[:-6],line[3:-3]-line[6:])
    return float(max((light>20).mean(1).max(),(dark>20).mean(1).max()))


def _panels(mask,image,box,shoulder,direction):
    import cv2
    x,y,r,b = box
    height = b-y
    top = max(0,int(shoulder-1.45*height))
    bottom = max(top,int(shoulder-.30*height))
    if height<28 or bottom-top<12:
        return
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask[top:bottom])
    for index,(u,v,w,h,area) in enumerate(stats[1:],1):
        if not (.35*height<w<1.65*height and .13*height<h<.85*height
                and .048*height**2<area<.53*height**2 and area>.18*w*h):
            continue
        yy,xx = np.where(labels==index)
        yy += top
        score = direction*xx-yy
        high = score>=np.percentile(score,98)
        tip = np.array([xx[high].mean(),yy[high].mean()])
        if (not .24*height<(tip[0]-(x+r)/2)*direction<1.25*height
                or not .42*height<=shoulder-tip[1]<=1.25*height):
            continue
        colors = image[yy,xx].astype(float)
        chroma = np.ptp(colors,axis=1)
        tint = np.median(colors[chroma>=np.percentile(chroma,80)],axis=0)
        yield tip,float(w),float(h),tint,xx,yy
