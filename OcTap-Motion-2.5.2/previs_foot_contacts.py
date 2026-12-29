"""Sparse support events for a shoe-only close-up without a usable body track.

Never infer an alternating walk from missing ankles. Require both shoes lifting
together in a stationary view, or measured stationary soles on successive edges
of an empty staircase. Keep events, not a copied screen-space trajectory.
"""
import numpy as np


def _shoes(boxes, h, w):
    points=[]
    for score,x,y,r,b,area in boxes:
        width=r-x
        if (score<=.26 or not .0015<=area<=.12 or width<.03*w
                or not .17*width<b-y<3*width):
            continue
        point=np.array([.5*(x+r)/w,b/h,width/w])
        if not any(np.linalg.norm(other[:2]-point[:2])<.4*point[2] for other in points):
            points.append(point)
    return sorted(points,key=lambda p:p[0])


def _flow(a,b,mask=None,*,positions=False):
    import cv2
    p=cv2.goodFeaturesToTrack(a,300,.004,4,mask=mask)
    if p is None:
        return np.empty((0,3 if positions else 2))
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p,None)
    back,valid,_=cv2.calcOpticalFlowPyrLK(b,a,q,None)
    keep=(ok[:,0]&valid[:,0]).astype(bool)&(np.linalg.norm((back-p)[:,0],axis=1)<1.2)
    flow=(q-p)[keep,0]
    if positions:
        return np.column_stack((flow,p[keep,0,0]/a.shape[1]))
    return flow


def _stationary(gray):
    """Check surviving texture outside the feet, even as the foreground grows."""
    h,w=gray[0].shape
    mask=np.zeros_like(gray[0])
    mask[:,:w//5]=mask[:,-w//5:]=255
    static=0
    for i in range(1,len(gray)):
        shift=_flow(gray[i-1],gray[i],mask)
        if len(shift)>=5 and np.median(np.linalg.norm(shift,axis=1))<.012*h:
            static+=1
    return static>=.7*(len(gray)-1)


def _flights(speed,ticks,fps):
    """Find independent bilateral rise, reversal and descent, including cropped soles."""
    flights=[]
    falling=np.min(speed,axis=1)>.015
    rising=np.min(-speed,axis=1)>.015
    for j in np.flatnonzero(falling):
        if flights and ticks[j]-flights[-1][1]<.18*fps:
            continue
        end=j+1
        while end<len(speed) and (falling[end] or (end+1<len(speed) and falling[end+1] and np.max(speed[end])>.015)):
            end+=1
        i=j-1
        while (i>=0 and ticks[j]-ticks[i]<.27*fps and
               (np.max(abs(speed[i]))>.014 or (i>0 and rising[i-1]))):
            i-=1
        i+=1
        if i>=j:
            continue
        # Advance towards the lens mixes image-space descent with lift.
        # Compare the reversal against the chord joining the two landings.
        trace=np.cumsum(speed[i:end],axis=0)
        rise=trace[-1]*np.arange(1,len(trace)+1)[:,None]/len(trace)-trace
        up=np.max(rise,axis=0)
        down=np.sum(np.maximum(0.,speed[j:end]),axis=0)
        span=(ticks[end]-ticks[i])/fps
        if .135<=span<=.49 and min(up)>.05 and min(down)>.07:
            flights.append((int(ticks[i]),int(ticks[end])))
    if len(flights)<3:
        return
    periods=np.diff([a for a,b in flights])/fps
    if any(a<=b for (_,b),(a,_) in zip(flights,flights[1:])):
        return
    if np.min(periods)<.26 or np.max(periods)>.98 or flights[0][0]>.7*fps or ticks[-1]-flights[-1][1]>.62*fps:
        return
    return flights


def _jump(gray,rows,ticks,fps):
    paired=[]
    for t,row in zip(ticks,rows):
        if len(row)!=2:
            continue
        a,b=row
        if (abs(a[1]-b[1])<.21 and .54<a[2]/b[2]<1.85 and
                1.15<(b[0]-a[0])/np.mean([a[2],b[2]])<4.2):
            paired.append((t,row))
    if len(paired)<max(8,.54*len(ticks)):
        return
    times,feet=zip(*paired)
    feet=np.array(feet)
    if (np.median(feet[:,:,2])<.08 or np.median(feet[:,:,1])<.55
            or np.max(np.diff(times))>.55*fps or not _stationary(gray)):
        return
    centers=np.array([np.interp(ticks,times,col) for col in feet[:,:,0].T]).T
    h,w=gray[0].shape
    half=.68*np.median(feet[:,:,2])
    speed=np.zeros((len(gray)-1,2))
    for i,(a,b) in enumerate(zip(gray,gray[1:])):
        for side,x in enumerate(centers[i]):
            mask=np.zeros_like(a)
            mask[round(.32*h):,max(0,round((x-half)*w)):round((x+half)*w)]=255
            shift=_flow(a,b,mask)
            if len(shift)>=3:
                speed[i,side]=np.median(shift[:,1])/h
    flights=_flights(speed,ticks,fps)
    if not flights:
        return
    # At least two real unclipped reversals must agree with the tracked texture.
    # A pair of stationary boots and moving cuffs alone cannot prove a jump.
    times=np.array(times)
    contacts=[]
    previous=0
    verified=0
    for start,end in flights+[(int(ticks[-1]),None)]:
        keep=(times>=previous)&(times<=start)
        if not keep.any():
            keep=abs(times-(start+previous)*.5)<=.23*fps
        if not keep.any():
            return
        base=np.median(feet[keep],axis=0)
        contacts.append(base.round(5).tolist())
        if end is None:
            break
        air=feet[(times>start)&(times<end)]
        if len(air) and base[:,1].max()<.98 and np.min(base[:,1]-air[:,:,1].min(0))>.05:
            verified+=1
        previous=end
    if verified>=2:
        return dict(kind='paired_jump',flights=flights,contacts=contacts,verified=verified)


def _stations(rows,ticks,fps):
    """Cluster consecutive still soles, requiring a moving second foot between supports."""
    stations=[]
    for index,points in enumerate(rows):
        for point in points:
            x,y,gauge=point
            if stations and (ticks[index]<=stations[-1][1] or y<stations[-1][3]+.12):
                continue
            cluster=[point]
            j=index+1
            while j<len(rows):
                center=np.median(cluster,axis=0)
                near=[q for q in rows[j] if abs(center[0]-q[0])<.026 and abs(center[1]-q[1])<.026
                      and abs(y-q[1])<.026]
                if not near:
                    break
                cluster.append(near[0])
                j+=1
            if len(cluster)>=3 and ticks[j-1]-ticks[index]>=.135*fps:
                stations.append([int(ticks[index]),int(ticks[j-1]),*np.median(cluster,axis=0).tolist()])
    if len(stations)<3:
        return
    t,_,x,y,gauge=np.array(stations).T
    step=np.diff(t)/fps
    if (y[0]>.2 or y[-1]<.86 or np.ptp(y)<.68 or np.any(np.diff(y)<.18)
            or np.min(step)<.23 or np.max(step)>.88 or np.ptp(x)>.47
            or gauge[-1]<1.04*gauge[0] or np.max(gauge)>.18):
        return
    moving=0
    for (a,b,x,y,_),(_,_,_,next_y,_) in zip(stations,stations[1:]):
        sweep=[q[1] for t,row in zip(ticks,rows) if a<=t<=b and len(row)==2
               for q in row if abs(q[1]-y)>.05 and q[1]<next_y]
        moving+=int(len(sweep)>=3 and np.ptp(sweep)>.13)
    if moving:
        return stations


def _edges(gray,stations):
    """A long step edge must agree with each of at least three supports."""
    import cv2
    h,w=gray.shape
    blur=cv2.GaussianBlur(gray,(0,0),.0055*w)
    gradient=cv2.Sobel(blur,cv2.CV_32F,0,1,ksize=3)
    slopes=np.linspace(-.66,.66,67)
    xs=np.arange(2,w-2,3)
    offsets=np.arange(-round(.072*h),round(.072*h)+1,2)
    edges=[]
    for _,_,x,y,_ in stations:
        ys=y*h+offsets[:,None,None]+slopes[None,:,None]*(xs-x*w)
        valid=(ys>1)&(ys<h-2)&(np.abs(xs-x*w)<.44*w)
        values=gradient[np.rint(ys).astype(int).clip(0,h-1),xs]*valid
        pos=np.sum(values>17,axis=-1)
        neg=np.sum(values<-17,axis=-1)
        score=np.maximum(pos,neg)*3/w
        j,k=np.unravel_index(np.argmax(score),score.shape)
        if score[j,k]>.20:
            edges.append(float(slopes[k]))
    if (len(edges)>=3 and abs(edges[-1]-edges[0])>.09 and
            np.all(np.diff(edges)*np.sign(edges[-1]-edges[0])>-.025)):
        return edges


def _clear_border(gray,ticks,fps,direction,last):
    """Fast flow can stop before a textureless sleeve clears the frame."""
    width=max(4,gray[0].shape[1]//20)
    edge=slice(-width,None) if direction>0 else slice(None,width)
    ref=gray[0][:,edge].astype(float)
    if np.std(ref)<12.:
        return last
    occupied=False
    for t,img in zip(ticks,gray):
        if t<last or t>last+.32*fps:
            continue
        delta=img[:,edge].astype(float)-ref
        delta-=np.clip(np.median(delta),-15.,15.)
        change=np.mean(abs(delta)>26.)
        if not occupied:
            if change<.55:
                break
            occupied=True
        elif change<.20:
            return int(t)
    return last


def _descent(gray,rows,ticks,fps):
    stations=_stations(rows,ticks,fps)
    if stations is None:
        return
    first=stations[0][0]
    start=stations[-1][1]
    if first<.26*fps or any(row for t,row in zip(ticks,rows) if t<first-.12*fps):
        return
    edges=_edges(gray[0],stations)
    if not edges or not _stationary(gray[:np.searchsorted(ticks,start)]):
        return
    # The torso must continue through the close foreground and leave sideways.
    # No truncation to shins once the shoes move outside the picture.
    motion=[]
    for i in range(np.searchsorted(ticks,start),len(ticks)-1):
        d=_flow(gray[i],gray[i+1],positions=True)
        fast=d[np.linalg.norm(d[:,:2],axis=1)>.017*gray[i].shape[0]]
        if len(fast)>=10:
            motion.append([ticks[i],*np.median(fast,axis=0)])
    if len(motion)<7:
        return
    times,vx,_,x=np.array(motion).T
    direction=np.sign(np.median(vx[len(vx)//2:]))
    passing=np.flatnonzero(direction*vx>.03*gray[0].shape[1])
    if (len(passing)<4 or np.sum(direction*vx[passing])<.46*gray[0].shape[1]
            or ticks[-1]-times[passing[-1]]>.36*fps or np.max(np.diff(times))>.19*fps):
        return
    rear=[(int(t),q[1]) for t,row in zip(ticks,rows) if start>=t>=stations[-1][0] and len(row)==2
          for q in row if abs(q[0]-stations[-1][2])>.06]
    crossing=None
    if len(rear)>=3 and rear[-1][1]>.94 and rear[-1][1]-rear[0][1]>.15:
        crossing=rear[-1][0]
    turn=times[passing[0]]
    foreground=x[(times>=turn-.24*fps)&(times<=turn)]
    last=int(times[passing[-1]]+np.median(np.diff(ticks)))
    return dict(kind='stair_descent',stations=stations,edges=edges,direction=int(direction),rear_exit=crossing,
                turn=int(turn),turn_x=float(np.median(foreground)),
                exit=_clear_border(gray,ticks,fps,direction,last))


def measure(path,n,fps,initial,observe,cancel):
    import cv2
    if not 1.25*fps<=n<=8*fps or fps<12:
        return
    if sum(bool(rows) for rows in initial.values())<3 or not any(len(rows)==2 for rows in initial.values()):
        return
    cap=cv2.VideoCapture(str(path))
    gray=[]
    rows=[]
    ticks=np.arange(0,n,max(1,round(fps/20)))
    try:
        for i in range(n):
            cancel()
            if not cap.grab():
                return
            if i!=ticks[len(gray)]:
                continue
            ok,image=cap.retrieve()
            if not ok:
                return
            h,w=image.shape[:2]
            image=cv2.resize(image,(512,max(64,round(512*h/w))),interpolation=cv2.INTER_AREA)
            boxes=initial[i] if i in initial else observe(image)
            shoes=_shoes(boxes,*image.shape[:2])
            if len(shoes)>2:
                return
            rows.append(shoes)
            gray.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
            if len(gray)==len(ticks):
                break
    finally:
        cap.release()
    plan = _jump(gray,rows,ticks,fps) or _descent(gray,rows,ticks,fps)
    if plan and plan['kind']=='paired_jump':
        if __package__:
            from .previs_jump_edge import observe as jump_edge,observe_lift
        else:
            from previs_jump_edge import observe as jump_edge,observe_lift
        evidence = jump_edge(gray,ticks,plan)
        if evidence:
            plan['jump_edge'] = evidence
        lift = observe_lift(gray,ticks,plan)
        if lift:
            plan['airborne_soles'] = lift
    if plan and plan['kind']=='stair_descent':
        if __package__:
            from .previs_stair_entry import entry
        else:
            from previs_stair_entry import entry
        try:
            earliest = entry(path,plan,fps,cancel)
        except (cv2.error,OSError,ValueError):
            earliest = None
        if earliest is not None:
            plan['edge_entry'] = earliest
    return plan
