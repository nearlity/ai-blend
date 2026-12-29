"""Recover a held string instrument only from a confirmed two-hand span."""
import re

import numpy as np


def _measure(frame, hands, model):
    result = model.predict(frame, device='cpu', imgsz=640, conf=.025, iou=.45,
                           agnostic_nms=True, retina_masks=True, verbose=False, max_det=8)[0]
    if result.masks is None:
        return
    pairs = zip(result.boxes.conf.cpu().numpy(),result.masks.data.cpu().numpy())
    score,mask = max(pairs, key=lambda pair: pair[0]*np.sqrt(pair[1].sum()))
    return _axis(mask, hands, score)


def _axis(mask, hands, score):
    if score<.035 or np.min(hands[:,2])<.35:
        return
    d = hands[1,:2]-hands[0,:2]
    span = np.linalg.norm(d)
    if abs(d[0])<max(.55*span,.18*mask.shape[1]):
        return
    y,x = np.nonzero(mask)
    if len(x)<.025*span**2:
        return
    points = np.c_[x,y]-hands[0,:2]
    t = (points@d)/span**2
    across = (points@[-d[1],d[0]])/span**2
    if max(np.min((t-k)**2+across**2) for k in (0,1))>.32**2:
        return
    # The body is wider, and the headstock protrudes beyond the fretting wrist.
    left,right = (np.sum(np.abs(t-k)<.18) for k in (.27,.73))
    a,b = np.quantile(t,[.02,.98])
    sign = np.sign(d[0])
    vote = sign*np.sign(left-right) if max(left,right)>1.32*min(left,right) else 0
    rows = []
    for u in np.arange(.34,1.08,.10):
        choose = np.abs(t-u)<.05
        if np.count_nonzero(choose)>max(4,.001*span**2):
            rows.append((np.median(x[choose]),np.median(y[choose])))
    if len(rows)<4 or np.ptp(np.array(rows)[:,0])<.19*span:
        return
    slope,constant = np.polyfit(*np.array(rows).T,1)
    if abs(slope)>1.45:
        return
    return [float(z) for z in (vote,slope,constant,score,span,sign*np.sign(a+b-1))]


def _bar(frame, span, at, slant, limit):
    """Paired edges on either side of the thin, contrasting neck."""
    import cv2
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    scale = min(1., 145./span)
    if scale < .95:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        scale = 1.
    span *= scale
    x,y = np.asarray(at)*scale
    h,w = gray.shape
    edges = cv2.Canny(gray,45,110)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 14, minLineLength=span*.26, maxLineGap=span*.062)
    if lines is None:
        return
    best = None
    columns = np.arange(round(x-span*.54),round(x+span*.54)).clip(0,w-1)
    offsets = np.arange(3,max(4,int(span*.19)))[:,None]
    for x1,y1,x2,y2 in lines[:,0]:
        if abs(x2-x1) < .24*span:
            continue
        slope = (y2-y1)/(x2-x1)
        line = y1+(x-x1)*slope
        if abs(slope-slant)>.51 or abs(line-y)>span*limit:
            continue
        ys = np.rint(y1+(columns-x1)*slope).astype(int)
        for direction in (1,-1):
            other = ys+direction*offsets
            inside = (other+direction*3<h)&(other+direction*3>=0)&(ys-direction*3<h)&(ys-direction*3>=0)
            near = gray[(ys-direction*3).clip(0,h-1),columns].astype(float)
            far = gray[(other+direction*3).clip(0,h-1),columns].astype(float)
            mid = gray[((ys+other)//2).clip(0,h-1),columns].astype(float)
            evidence = inside*np.clip(np.maximum(np.minimum(near,far)-mid,mid-np.maximum(near,far))/65,0,1)
            rank = evidence.mean(1)-.24*abs(offsets.ravel()/span-.095)
            ix = int(np.argmax(rank))
            center = line+direction*offsets[ix,0]*.5
            score = rank[ix]-.15*abs(center-y)/span-.14*abs(slope-slant)
            if score>.23 and (best is None or best[0]<score):
                best = float(score),float(center/scale),float(slope)
    return best


def _smooth(values, frames):
    radius = int(max(1,round(frames)))
    kernel = 1+radius-np.abs(np.arange(-radius,radius+1))
    return np.convolve(np.pad(values,radius,'edge'),kernel/kernel.sum(),'valid')


def _tail(images,span,at,angle,count,fps):
    bars = []
    for i,frame in images.items():
        bar = _bar(frame,span,at,angle,.38)
        if bar and bar[0]>.395:
            bars.append((i,*bar[1:]))
    if len(bars)<max(3,.4*len(images)) or bars[-1][0]<count-.24*fps:
        return
    t,center,slope = np.array(bars).T
    if np.ptp(center)>.55*span or np.ptp(slope)>.65:
        return
    return t,center,slope


def _plan(images,uv,fps,model,cancel):
    n = len(uv)
    rows = []
    for i,frame in images.items():
        cancel()
        try:
            result = _measure(frame,uv[i,9:11],model)
        except (RuntimeError,ValueError,IndexError):
            return
        if result is not None:
            rows.append((i,*result))
    stable = [r for r in rows if r[4]>.20]
    if len(stable)<max(5,.34*len(images)) or stable[0][0]>.24*fps:
        return
    votes = np.array(stable)
    sign = np.sign(votes[:,1].mean())
    if abs(votes[:,1].mean())<.35 or sign*votes[:,6].mean()<-.66:
        return
    span = np.median(votes[:,5])
    side = int(np.median(uv[votes[:,0].astype(int),10,0]-uv[votes[:,0].astype(int),9,0])*sign>0)
    hand = uv[:,10-side]
    elbow = uv[:,8-side]
    fretting = uv[:,9+side]
    t = np.arange(n)
    stop = int(stable[-1][0])
    good = [r for r in rows if r[0]<=stop+.50*fps and (r[4]>.13 or abs(r[2])>.23)]
    valid = (hand[:,2]>.38)&(elbow[:,2]>.35)&(fretting[:,2]>.38)&(sign*(fretting[:,0]-hand[:,0])>.45*span)
    if valid[:stop+1].mean()<.77:
        return
    # The hole lies just beyond the end of the measured forearm. Fit the board
    # to mask medians across both wrists, not to the oscillating strumming hand.
    p = hand[:,:2]+.24*(hand[:,:2]-elbow[:,:2])
    x0 = np.median(p[:stop+1,0][valid[:stop+1]])
    ref = x0+sign*.47*span
    axis = [(i,a,a*ref+b) for i,_,a,b,*_ in good]
    neck = _smooth(fretting[:,1],.10*fps)
    swing = stop<n-1-.4*fps
    u = np.interp(t,t[valid],p[valid,0])
    x = _smooth(u,.14*fps)
    tagged = None
    if swing:
        # An overhead pass requires an observed lift, then a shoulder-order
        # reversal and a measured new neck below the shoulders after the turn.
        valid_order = ((uv[:,6,0]-uv[:,5,0])*sign*(2*side-1)<0)&(uv[:,5:7,2].min(1)>.32)
        window = np.flatnonzero((t>=stop-.2*fps)&(t<=stop+.63*fps)&valid)
        if not len(window) or not np.any(valid_order[stop:]):
            return
        peak = int(window[neck[window].argmin()])
        shoulder = uv[:,5:7,1].mean(1)
        if shoulder[peak]-neck[peak]<.44*span or neck[peak]>np.median(neck[:stop])-.19*span:
            return
        end = np.flatnonzero(valid_order&(t>=peak))
        tail_start = int(end[0])
        tail = _tail({i:f for i,f in images.items() if i>=tail_start},span,
                     (ref,np.median(shoulder[end])+.45*span),-.13*sign,n,fps)
        if tail is None or tail[0][0]-peak>1.45*fps:
            return
        tt,yy,aa = tail
        axis = [a for a in axis if a[0]<=peak+.18*fps]
        if not axis:
            return
        baseline = np.median(votes[:,2])
        lift = np.clip((neck[peak]-hand[peak,1])/span*sign,-.98,.98)
        last = axis[-1]
        # Carry the measured diagonal through occlusion, using the gripping
        # wrist on the other side of the turn until it reaches the new neck.
        for j in range(last[0]+1,int(tt[0])):
            if fretting[j,2]>.4 and (fretting[j,0]-ref)*sign>.15*span:
                a = np.interp(j,[last[0],tt[0]],[last[1],aa[0]])
                a += .18*sign*np.sin(np.pi*(j-last[0])/(tt[0]-last[0]))*(lift-baseline)*sign
                axis.append((j,a,fretting[j,1]+a*(ref-fretting[j,0])-.10*span))
        axis.extend(zip(tt,aa,yy))
        x[peak:] = np.interp(t[peak:],[peak,tail_start],[x[peak],x0])
        tagged = [peak,tail_start,float(yy[-1]),float(aa[-1])]
    i,a,y = np.array(axis).T
    center = _smooth(np.interp(t,i,y),.105*fps)
    tilt = _smooth(np.interp(t,i,a),.115*fps)
    y = center+(x-ref)*tilt
    strike = np.clip((p[:,1]-y-(p[:,0]-x)*tilt)/span,-.25,.25)
    strike = _smooth(np.interp(t,t[valid],strike[valid]),.025*fps)
    return dict(side=side,sign=int(sign),span=float(span),ref=float(ref),turn=tagged,
                samples=len(stable),path=np.c_[x,y,tilt,strike].round(4).tolist())


def _next(images,prior,n,fps):
    span,ref = prior['span'],prior['ref']
    _,_,y,a = prior['turn']
    tail = _tail(images,span,(ref,y),a,n,fps)
    if tail is None or tail[0][0]>.18*fps or abs(tail[1][0]-y)>.22*span:
        return
    time,center,angle = tail
    t = np.arange(n)
    x = prior['path'][-1][0]
    a = _smooth(np.interp(t,time,angle),fps*.12)
    y = _smooth(np.interp(t,time,center),fps*.12)+(x-ref)*a
    return dict(side=prior['side'],sign=prior['sign'],span=span,ref=ref,continuation=True,previous=prior['shot'],
                samples=len(time),path=np.c_[np.full(n,x),y,a,t*0.].round(4).tolist())


def _span_probe(uv, width, fps):
    """A missed caption can warrant segmentation, never a prop by itself."""
    window = uv[:max(1,round(fps*1.15))]
    if len(window) < max(6,round(.42*fps)):
        return False
    p = window[:,[5,6,9,10]]
    delta = p[:,3,:2]-p[:,2,:2]
    span = np.abs(delta[:,0])
    shoulders = np.linalg.norm(p[:,1,:2]-p[:,0,:2], axis=1)
    vertical = (p[:,2:,1]-p[:,:2,1]).mean(axis=1)
    good = ((p[:,:,2].min(axis=1)>.45) & np.isfinite(p).all(axis=(1,2))
            & (span>.18*width) & (shoulders>.075*width)
            & (span>.72*shoulders) & (span<2.1*shoulders)
            & (np.abs(delta[:,1])<.62*span)
            & (np.abs(vertical)<1.15*shoulders))
    if good.mean()<.72 or not good[:max(1,round(.24*fps))].any():
        return False
    # Channel changes, crossing hands and clapping do not define a rigid axis.
    offsets = delta[good]
    spread = np.linalg.norm(offsets-np.median(offsets,axis=0),axis=1)
    return bool(np.quantile(spread,.8)<.19*np.median(span[good]))


def prepare(data,shot,info,cancel):
    if __package__:
        from . import previs_string_instrument_seated as seated
    else:
        import previs_string_instrument_seated as seated
    return seated.prepare(data,shot,info,cancel,_bar,_smooth)


def install(scene,shot,actors,cam,w,h,fps):
    if (shot.get('string_instrument') or {}).get('kind')!='seated_strings':
        return
    from . import previs_string_instrument_scene as seated
    return seated.install(scene,shot,actors,cam,w,h,fps)


def collect(data,cancel,retake=None):
    if __package__:
        from .previs_prop_observation import _images
        from .previs_source_joints import observations
        from .previs_footwear import _model
    else:
        from previs_prop_observation import _images
        from previs_source_joints import observations
        from previs_footwear import _model
    fps = float(data['fps'])
    reports = (data.get('prop_review') or {}).get('shots',[])
    hints = {str(row['shot']) for row in reports if any(
        re.search(r'\b(guitar|ukulele|banjo)\b',str(x.get('source','')),re.I)
        for x in row.get('candidates',[]))}
    if (data.get('held_prop_mode')!='AUTO' or data.get('block_model')!='REFERENCE'
            or data.get('motion_profile')!='SIMPLIFIED' or any(data.get('cast_signature', ()))):

        return
    previous = model = None
    for shot in data['shots']:
        take = previous
        previous = None
        if retake and str(shot['id'])!=str(retake):
            continue
        if (shot.get('racket') or shot.get('tabletop') or shot.get('seated_workspace')
                or shot.get('seated_ensemble') or shot.get('suspended_seat') or
                (shot.get('string_instrument') or {}).get('kind')=='seated_strings'):
            continue
        shot.pop('string_instrument',None)
        actors = shot.get('actors',[])
        if len(actors)!=1 or shot.get('held_props') or actors[0].get('schematic'):
            continue
        actor = actors[0]
        first = int(shot['first'])
        n = int(shot['end'])-first
        carry = (take and take['end']==first and take.get('turn') and take.get('color')
                 and actor.get('color_id')==take['color'])
        if n<6:
            continue
        uv = None
        hinted = str(shot['id']) in hints
        if not carry and not hinted:
            uv = observations(shot,actor,(data['width'],data['height']),fps)
            if not _span_probe(uv,data['width'],fps):
                continue
        count = min(125,max(8,round(12*n/fps)))
        idx = set(np.rint(np.linspace(0,n-1,count)).astype(int))
        # Short, low-resolution samples only. Avoid holding full-sized video.
        import cv2
        scale = min(1.,480./data['height'],720./data['width'])
        images = {i:cv2.resize(f,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                  if scale<1. else f for i,f in _images(data,first,idx,cancel)}
        if len(images)<.8*len(idx):
            continue
        plan = _next(images,take,n,fps) if carry else None
        if not plan and (hinted or uv is not None):
            if model is None:
                try:
                    model = _model({'guitar','bass guitar','ukulele','banjo'})
                except (ImportError,OSError,RuntimeError,ValueError):
                    return
            if model is None:
                return
            if uv is None:
                uv = observations(shot,actor,(data['width'],data['height']),fps)
            uv = uv.copy()
            uv[:,:,:2] *= scale
            plan = _plan(images,uv,fps,model,cancel)
        if plan:
            plan.update(shot=str(shot['id']),color=actor.get('color_id'),end=int(shot['end']),actor=str(actor['id']),scale=scale)
            shot['string_instrument'] = previous = plan
