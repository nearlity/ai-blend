"""Verify a late-start carrier from real torso crops before pose inference."""
import cv2
import numpy as np

if __package__:
    from . import previs_flag_pixels as flags
else:
    import previs_flag_pixels as flags


def _seed(run,frames,bgs,fps):
    boxes=np.asarray(run['boxes'])
    sign=np.sign(np.median(boxes[-6:,0])-np.median(boxes[:6,0]))
    rows=[]
    for i,b in enumerate(boxes,run['first']):
        if i not in bgs:
            continue
        x,y,r,v=b
        h=v-y
        image=frames[i]
        mask=flags._cloth(image,bgs[i])
        for tip,width,height,tint,_,_ in flags._panels(mask,image,b,y+.18*h,sign):
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            strengths=[]
            for u0 in (.0,.10,.20,.30):
                for v0 in (.24,.37,.48):
                    anchor=np.array([.5*(x+r)+sign*u0*h,y+v0*h])
                    strengths.append(flags._shaft(gray,anchor,tip-anchor))
            if max(strengths)>.30:
                rows.append((i,*tip,*tint,width/height))
                break
    if len(rows)<max(8,.35*fps):
        return
    a=np.array(rows)
    if (a[0,0]-run['first']>.35*fps or a[-1,0]-a[0,0]<.80*fps
            or sign*(np.median(a[-3:,1])-np.median(a[:3,1]))<.16*image.shape[1]
            or np.ptp(np.percentile(a[:,6],[10,90]))<.30):
        return
    tint=np.median(a[:,3:6],axis=0)
    if np.percentile(np.linalg.norm(a[:,3:6]-tint,axis=1),75)<54:
        return tint


def components(image,bg,tint):
    channel=np.linalg.norm(image.astype(float)-tint,axis=2)
    fg=(np.max(np.abs(image.astype(float)-bg),axis=2)>30)
    m=(channel<86)&fg
    mask=np.uint8(m)
    _,labels,stats,_=cv2.connectedComponentsWithStats(cv2.dilate(mask,np.ones((4,4),'uint8')))
    for j,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<24:continue
        v,u=np.where((labels==j)&m)
        if len(u)<8:continue
        yield np.array([u.mean(),v.mean(),u.min(),u.max(),v.min(),v.max(),len(u)])


def trace_color(images,bgs,tint,box,first,fps):
    x,y,r,b=box
    span=b-y
    cx=.5*(x+r)
    last=first
    markers=[]
    for i in sorted((i for i in bgs if i<first),reverse=True):
        rows=[]
        for xx,yy,a,c,u,v,count in components(images[i],bgs[i],tint):
            if (not y-.80*span<yy<y-.04*span or not .08*span<c-a<1.10*span
                 or abs(cx-xx)>.39*span or count<.003*span**2):continue
            rows.append((abs(cx-xx)/span-.12*min(count/span,2),xx,yy,a,c))
        if not rows:
            if last-i>.46*fps:break
            continue
        _,cx,cy,a,c=min(rows)
        markers.append([i,cx,cy,a,c])
        last=i
    return np.array(markers[::-1])


def probe(model,device,img,cx,top,scale):
    h,w=img.shape[:2]
    width=min(w,round(2.15*scale))
    height=min(h,round(1.73*scale))
    i=int(np.clip(round(cx-.5*width),0,w-width))
    j=int(np.clip(round(top-.47*scale),0,h-height))
    tile=img[j:j+height,i:i+width]
    boxes=model.predict(tile,classes=[0],conf=.16,imgsz=480,device=device,half=device==0,verbose=False)[0].boxes
    return [(np.array(box,float)+[i,j,i,j],float(conf))for box,conf in zip(boxes.xyxy.cpu().numpy(),boxes.conf.cpu().tolist())]


def backtrace(model,device,frames,origin,fps,cancel,markers):
    start=int(origin['first'])
    x,y,r,b=origin['boxes'][0];scale=b-y
    sign=np.sign(np.median(np.array(origin['boxes'])[-6:,0])-x)
    cx=(x+r)*.5;top=y;dt=max(1,round(fps/5))
    velocity=sign*np.clip((np.median(np.array(origin['boxes'])[1:dt+1,0])-x)*sign/(dt*.5),.005*scale,.016*scale)
    rows=[];gap=0
    for i in range(start-1,-1,-dt):
        cancel()
        elapsed=dt if rows else 1
        marker=np.interp(i,markers[:,0],markers[:,1])
        guess=.70*(cx-velocity*elapsed)+.30*(marker-.06*sign*scale)
        def rank(votes):
            for b,c in votes:
                a,t,u,v=b
                off=abs(.5*(a+u)-guess)
                di=sign*(marker-.5*(a+u))
                if (not -.14*scale<di<.225*scale or off>.17*scale or abs(t-top)>.106*scale or not .44*scale<(v-t)<1.23*scale
                        or not max(.14*scale,.51*(r-x))<(u-a)<.56*scale):
                    continue
                quality=c-1.9*off/scale-.46*abs(di)/scale-1.25*abs(t-top)/scale
                if quality>-.03:yield quality,b,c
        options=list(rank(probe(model,device,frames[i],guess,top,scale)))
        if not options or options[0][0]<.20:
            extra=list(rank(probe(model,device,frames[i],guess,top,.81*scale)))
            options+=extra
        if not options:
            options=list(rank(probe(model,device,frames[i],marker,top,1.26*scale)))
        if not options:
            cx=guess;gap+=dt
            if gap>.74*fps:break
            continue
        _,bb,p=max(options,key=lambda k:k[0])
        c=.5*(bb[0]+bb[2])
        if rows:
            velocity=.66*velocity+.34*sign*np.clip(sign*(cx-c)/elapsed,.002*scale,.023*scale)
        cx=c;top=.76*top+.24*bb[1]
        rows.append((i,bb,p));gap=0
    return rows[::-1]


def _bridge(origin,markers,rows,fps):
    if len(rows)<7:
        return
    start=origin['first']
    x,y,r,b=origin['boxes'][0]
    length=b-y
    ticks=np.array([i for i,_,_ in rows])
    boxes=np.array([bb for _,bb,_ in rows])
    confidence=np.array([c for _,_,c in rows])
    if (start-ticks[-1]>.29*fps or ticks[0]-markers[0,0]>.30*fps
            or np.max(np.diff(ticks))>.86*fps or np.median(confidence)<.46
            or np.count_nonzero(confidence>.50)<5 or confidence[0]<.43):
        return
    sign=np.sign(np.median(np.array(origin['boxes'])[-6:,0])-x)
    cx=.5*(boxes[:,0]+boxes[:,2])
    if (np.min(sign*np.diff(cx))<-.06*length or np.max(np.abs(np.diff(cx)/np.diff(ticks)))>.043*length
            or abs(cx[-1]-.5*(x+r))>.11*length or (cx[-1]-cx[0])*sign<.31*length):
        return
    data=np.r_[boxes,[origin['boxes'][0]]]
    f=np.arange(ticks[0],start)
    interp=np.stack([np.interp(f,np.r_[ticks,start],v)for v in data.T],axis=1)
    if np.percentile(np.abs(np.interp(f,markers[:,0],markers[:,1])-.5*(interp[:,0]+interp[:,2])),90)>.23*length:
        return
    return int(f[0]),interp.tolist(),np.isin(f,ticks).tolist()


def _duplicates(people,subject,start,boxes,fps):
    if __package__:
        from .person_tracking import _box_overlap
    else:
        from person_tracking import _box_overlap
    moves=[]
    for p in people:
        if p is subject: continue
        for run in p['runs']:
            observed=run.get('observed',[True]*len(run['boxes']))
            aliases=[]
            for j,bb in enumerate(run['boxes']):
                f=run['first']+j-start
                if not 0<=f<len(boxes) or not observed[j]:
                    continue
                if _box_overlap(bb,boxes[f])>.55:
                    aliases.append(j)
            if not aliases:
                continue
            # Cut only a duplicated opening with a measured independent continuation.
            prev=aliases[-1]+1
            later=[j for j,v in enumerate(observed)if j>=prev and v]
            if (len(p['runs'])!=1 or 'observed' not in run or aliases!=[j for j,v in enumerate(observed[:prev])if v]
                    or not later or later[0]>.49*fps or len(later)<6):
                return
            t=later[0]+run['first']-start
            if not 0<=t<len(boxes) or _box_overlap(run['boxes'][later[0]],boxes[t])>.32:
                return
            moves.append((p,later[0]))
    return moves


def recover(video,people,count,width,height,fps,model,device,cancel):
    if not (20<=fps<=35 and 6<=len(people) and 2.*fps<count<=14*fps and 240<=width<=720 and 146<=height<=width):
        return
    candidates=[]
    for p in people:
        if (len(p['runs'])!=1 or p.get('role_type') or not p['runs'][0].get('observed')
                or not p['runs'][0]['observed'][0]):
            continue
        run=p['runs'][0]
        x,y,r,b=run['boxes'][0]
        if (not .8*fps<=run['first']<=4.5*fps or run['end']-run['first']<1.25*fps
                or not .16*height<=b-y<.57*height or y<.23*height
                or abs(run['boxes'][-1][0]-x)<.22*width):
            continue
        candidates.append(p)
    if not candidates:
        return
    cap=cv2.VideoCapture(str(video))
    images={}
    stride=max(1,round(fps/10))
    first=max(p['first'] for p in candidates)
    try:
        for i in range(count):
            if i%12==0:cancel()
            if not cap.grab():return
            if i>first and i%stride:continue
            ok,img=cap.retrieve()
            if not ok:return
            images[i]=img
    finally:
        cap.release()
    bgs=flags._background({i:v for i,v in images.items()if not i%stride})
    matches=[]
    for p in candidates:
        run=p['runs'][0]
        result=_seed(run,images,bgs,fps)
        if result is not None:
            markers=trace_color(images,bgs,result,run['boxes'][0],run['first'],fps)
            if len(markers)>=.7*run['first']/stride and markers[0,0]<.35*fps:
                matches.append((p,markers))
    if len(matches)!=1:return
    p,markers=matches[0]
    run=p['runs'][0]
    # model.track leaves callbacks which would run a new tracker on the
    # individual crops and suppress exactly the weak boxes we are testing.
    callbacks = dict(model.callbacks)
    try:
        model.reset_callbacks()
        rows = backtrace(model,device,images,run,fps,cancel,markers)
    finally:
        model.callbacks.update(callbacks)
    result=_bridge(run,markers,rows,fps)
    if result is None:return
    start,extra,observed=result
    moves=_duplicates(people,p,start,extra+run['boxes'],fps)
    if moves is None:return
    for other,j in moves:
        prev=other['runs'][0]
        prev['boxes']=prev['boxes'][j:]
        prev['observed']=prev['observed'][j:]
        prev['first']+=j
        other.update(first=prev['first'],observed_frames=sum(prev['observed']))
    report=dict(actor=str(p['id']),before=run['first'],after=start,probes=sum(observed),
                dedup=[str(o['id']) for o,_ in moves])
    run.update(first=start,boxes=extra+run['boxes'],observed=observed+run['observed'])
    p.update(first=start,observed_frames=sum(run['observed']),carrier_prefix=dict(**report,markers=markers.round(2).tolist()))
    return report
