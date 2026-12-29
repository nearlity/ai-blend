"""Worker-side evidence for a back-facing partner hold. No Blender or disk writes."""
import numpy as np
if __package__:
    from .previs_exchange_shoulder import _window, _norm
else:
    from previs_exchange_shoulder import _window, _norm

def palm_patch(cv,bgr,partner,arm,sign):
    h,w=bgr.shape[:2]
    # Keep the observation local, wholly within the picture, and facing the tracked partner.
    elbow,hand=arm[5:9].reshape(2,2)
    if (arm[10]<.95 or np.sign(elbow[0]-hand[0])!=sign or partner[2]<.8 or arm[4]-partner[4]<.08
            or not 0.02*h <= sign*(hand[0]-partner[0]) <= .21*h
            or not .035*h <= hand[1]-partner[1] <= .22*h):
        return
    x,y=map(int,np.rint(hand))
    x0,y0=round(.15*h),round(.07*h)
    if x-x0<0 or x+x0>=w or y-y0<0 or y+y0>=h:
        return
    u,v=np.meshgrid(np.arange(-x0,x0+1)*sign,np.arange(-y0,y0+1))
    lab=cv.cvtColor(bgr[y-y0:y+y0+1,x-x0:x+x0+1],cv.COLOR_BGR2LAB).astype(float)
    def near(a,b,r):
        return np.median(lab[(u/h-a)**2+(v/h-b)**2<r*r],0)
    desired=near(-.031,0,.011)
    clothing=near(.044,.002,.014)
    base=near(-.124,0,.014)
    across=near(-.054,.045,.013)
    colour=desired[1:]-base[1:]
    diff=np.linalg.norm(colour)
    if (diff<8. or np.linalg.norm(desired[1:]-clothing[1:])<8.
            or np.linalg.norm(across[1:]-base[1:])>.9*diff):
        return
    grade=(lab[:,:,1:]-base[1:])@colour/(diff**2)
    region=(grade>.47)&(grade<1.75)&(np.abs(lab[:,:,0]-desired[0])<82.)
    region&=(u>-.132*h)&(u<.027*h)&(abs(v)<.035*h)
    mask=cv.morphologyEx(region.astype('uint8'),cv.MORPH_CLOSE,np.ones((2,2),'uint8'))
    labels,cc,stats,mean=cv.connectedComponentsWithStats(mask)
    results=[]
    for k in range(1,labels):
        left,top,width,height,count=stats[k]
        part=cc==k
        if (not .035*h<width<.146*h or not .021*h<height<.089*h or width<.85*height
                or count<.00135*h*h or not np.any(part&(abs(u+.031*h)<.009*h)&(abs(v)<.01*h))):
            continue
        X=np.percentile(u[part],[7.,50.,93.]); Y=np.median(v[part])
        if X[0]>-.036*h or abs(X[2])>.034*h or abs(Y)>.023*h:
            continue
        # The terminal region is the inner part of the measured hand, not its edge pixel.
        tip=x+sign*(X[0]+.18*(X[2]-X[0]))
        results.append([tip,y+Y,x+sign*X[1],y+Y,x+sign*X[2],X[2]-X[0],height,count])
    return np.asarray(results[0]) if len(results)==1 else None



def _colour(colours):
    m = np.median(colours, axis=0)
    s = np.clip(1.4826*np.median(abs(colours-m),axis=0), [17, 3.5, 3.5], [44., 9., 9.])
    return m,s


def _loss(lab, model):
    c, sigma = model
    return np.sum(((lab-c)/sigma)**2, axis=-1)


def rim_trace(frames, lead, rear, start, size, fps, sign, repeated=()):
    """Learn local appearance while separated. Stop at ambiguity or loss, even if elbow flow continues."""
    import cv2 as cv
    w,h = size
    out = np.zeros(len(rear))
    if (sign not in (-1.,1.) or min(size)<96 or not 12<=fps<=60 or start not in range(max(2,round(.12*fps)),len(rear))
            or lead.shape!=(len(rear),5) or rear.shape!=(len(rear),12) or not np.isfinite(lead).all() or not np.isfinite(rear).all()):
        return out
    pos,neg = [],[]
    gate = max(1,round(.12*fps))
    for k in range(max(0,start-round(.95*fps)), start):
        if (k not in frames or k in repeated or min(lead[k,2],rear[k,2])<.8
                or rear[k,4]-lead[k,4]<.08):
            continue
        sep = (rear[k,0]-lead[k,0])*sign
        if not .098*h<=sep<=.27*h or abs(rear[k,1]-lead[k,1])>.10*h:
            continue
        lab = cv.cvtColor(frames[k], cv.COLOR_BGR2LAB)
        x,y = np.round(rear[k,:2]).astype(int)
        u,v = np.round(lead[k,:2]).astype(int)
        r = max(2,round(.031*h))
        if min(x,u,y,v)<2*r or max(x,u)+2*r>=w or max(y,v)+2*r>=h:
            continue
        pos.append(lab[y:y+r,x-r:x+r].reshape(-1,3))
        neg.append(lab[v:v+r,u-r:u+r].reshape(-1,3))
    if len(pos)<gate or np.median((rear[start-gate:start,0]-lead[start-gate:start,0])*sign)<=0:
        return out
    a,b = map(lambda rows:_colour(np.concatenate(rows)),(pos,neg))
    if (np.linalg.norm((a[0]-b[0])/np.maximum(a[1],b[1]))<2.5
            or max(a[1][1:])>8. or np.linalg.norm((a[0][1:]-b[0][1:])/a[1][1:])<1.7):
        return out
    history = []
    for k in range(start-gate,len(rear)):
        if (k not in frames or (rear[k,0]-lead[k,0])*sign<-.01*h or lead[k,2]<.8
                or rear[k,4]-lead[k,4]<.08):
            break
        if k in repeated:
            out[k] = out[k-1]
            continue
        u,v = np.round(lead[k,:2]).astype(int)
        l,r,t,bottom = round(u-.16*h),round(u+.16*h),round(v-.035*h),round(v+.076*h)
        if l<0 or t<0 or r>=w or bottom>=h:
            break
        crop=frames[k][t:bottom,l:r]
        lab=cv.cvtColor(crop,cv.COLOR_BGR2LAB).astype(float)
        inside=_loss(lab,a)
        good=(inside<6.) & (inside+4.<_loss(lab,b))
        mask=cv.morphologyEx(good.astype('uint8'),cv.MORPH_OPEN,np.ones((2,2),'uint8'))
        n, cc, stats, ctr=cv.connectedComponentsWithStats(mask)
        found=[]
        for i in range(1,n):
            x,y,width,height,area=stats[i]
            if area<.0009*h*h or height<.038*h or width<.018*h:
                continue
            xy=ctr[i]+[l-u,t-v]
            if not .008*h<xy[0]*sign<.118*h or abs(xy[1])>.061*h:
                continue
            if history and np.linalg.norm(xy-history[-1])>.034*h:
                continue
            width=np.percentile((cc==i).sum(1),80)
            if .012*h<width<.11*h:
                found.append((xy,width))
        if len(found)!=1:
            break
        xy,width=found[0]
        history.append(xy)
        out[k]=width
    out[:start]=0.
    if len(history)<2*gate or not (out[start:start+gate]>0).all():
        out[:]=0.
    return out



def measure(frames, actor, lead, rear, size, fps, repeats=()):
    """Return a shot-local palm patch and an independently observed head rim.

    Only the verified direction is supported. Ambiguous wrists, mirrored cases,
    cropped reference windows and missing exposures deliberately decline.
    """
    import cv2 as cv
    if (not 20 <= fps <= 60 or len(size)!=2 or min(size)<96
            or not isinstance(rear,np.ndarray) or rear.ndim!=2
            or np.shape(lead)!=(len(rear),5) or not np.isfinite(lead).all()):
        return
    window=_window(actor,rear,np.asarray(size),fps,repeats)
    if not window or window[1:]!=(0,1.):
        return
    first,side,sign=window
    hands=np.zeros((len(rear),8))
    for k in range(len(rear)-1,max(-1,first-round(.75*fps)-1),-1):
        bgr=frames.get(k)
        if bgr is None or bgr.shape!=(size[1],size[0],3) or bgr.dtype!=np.uint8:
            return
        row=palm_patch(cv,bgr,lead[k],rear[k],sign)
        if row is None or rear[k,9]!=side:
            break
        hands[k]=row
    ids=np.flatnonzero(hands[:,7]>0)
    if not len(ids) or ids[0] in repeats or first-ids[0]<.25*fps:
        return
    residual=hands[ids,:2]-rear[ids,7:9]
    if (np.max(_norm(np.diff(residual,axis=0)))>.042*size[1]
            or np.median(rear[first:,6]-hands[first:,1])<.02*size[1]):
        return
    rim=rim_trace(frames,lead,rear,first,size,fps,sign,repeats)
    if np.any(rim):
        return hands,rim


def trace_video(source, actor, lead, rear, size, fps, repeats=(), cancel=lambda: None):
    """Worker side only. Read the shot-local video on its own exposure clock."""
    import cv2 as cv
    window=_window(actor,rear,np.asarray(size),fps,repeats)
    if not window or window[1:]!=(0,1.):
        return
    first=window[0]
    w,h=size
    t0=max(0,first-round(.95*fps))
    if not (0<first<len(rear) and (len(rear)-t0)*w*h*3 <= 128*1024*1024):
        return None
    cap=None
    try:
        cap=cv.VideoCapture(str(source),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
        if (not cap.isOpened() or cap.get(cv.CAP_PROP_FRAME_COUNT)!=len(rear)
                or abs(cap.get(cv.CAP_PROP_FPS)-fps)>.01):
            return None
        if t0 and not cap.set(cv.CAP_PROP_POS_FRAMES,t0):
            return None
        frames={}
        for t in range(t0,len(rear)):
            cancel()
            ok,x=cap.read()
            if not ok or x.shape!=(h,w,3):
                return None
            frames[t]=x
        return measure(frames,actor,lead,rear,size,fps,repeats)
    except (cv.error,AttributeError):
        return None
    finally:
        if cap is not None:
            cap.release()

def _pair(shot):
    """Bind measurements to the actual targets and their shot-local clock."""
    import hashlib
    if any(shot.get(key) for key in ('held_props','contact_groups','grasp_segments')):
        return
    count=shot['end']-shot['first']
    pair={}
    for actor in shot['actors']:
        sub=actor.get('continuity_subject') or {}
        if sub.get('kind')!='exchange' or not sub.get('overlap_pair'):
            continue
        with np.load(sub['path'],allow_pickle=False) as source:
            targets=source['targets']
        if targets.shape not in ((count,5),(count,12)) or not np.isfinite(targets).all():
            return
        side=targets.shape[1]
        if side in pair:
            other,previous=pair[side]
            if side==12 or str(other['id'])!=str(actor['id']) or not np.array_equal(previous,targets):
                return
        pair[side]=actor,targets
    if set(pair)!={5,12} or str(pair[5][0]['id'])==str(pair[12][0]['id']):
        return
    digest=hashlib.sha256()
    for side in (5,12):
        actor,targets=pair[side]
        digest.update(str(actor['id']).encode())
        digest.update(np.ascontiguousarray(targets).tobytes())
    digest.update(str(shot['id']).encode())
    digest.update(np.asarray([shot['first'],shot['end'],*shot.get('repeated_exposures',())],'<i8').tobytes())
    return digest.hexdigest(),pair[12][0],pair[5][1],pair[12][1]


def capture(shot, source, size, fps, cancel=lambda: None):
    """Worker. Return a small JSON-safe record for this shot only. Never edit either subject."""
    try:
        pair=_pair(shot)
    except (OSError,KeyError,ValueError,TypeError,IndexError):
        return
    if pair is None:
        return
    key,actor,lead,rear=pair
    data=trace_video(source,actor,lead,rear,size,fps,shot.get('repeated_exposures',()),cancel)
    if data is None:
        return
    hands,rim=data
    first=int(np.flatnonzero(hands[:,7])[0])
    return dict(signature=key,size=list(map(int,size)),fps=float(fps),
                hands=hands[first:].tolist(),rim=rim[first:].tolist())


def decode(shot, record, size, fps):
    """Blender. Refuse stale, truncated or mismatched records before reading the scene."""
    if not isinstance(record,dict):
        return
    try:
        if record.get('size')!=list(size) or record.get('fps')!=fps:
            return
        pair=_pair(shot)
        if not pair or record.get('signature')!=pair[0]:
            return
        n=len(pair[-1])
        patch=np.asarray(record['hands'],float)
        edge=np.asarray(record['rim'],float)
        m=len(edge)
        if (not 0<m<=n or edge.shape!=(m,) or patch.shape!=(m,8)
                or not np.isfinite(patch).all() or not np.isfinite(edge).all()
                or np.any(patch[:,7]<=0.) or np.any(edge<0.)):
            return
        return np.pad(patch,((n-m,0),(0,0))),np.pad(edge,(n-m,0))
    except (OSError,KeyError,ValueError,TypeError,IndexError):
        return
