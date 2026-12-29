"""Bind a moving shaft and deforming cloth to an unambiguous observed wrist track."""
from pathlib import Path
import json

import numpy as np

if __package__:
    from .previs_flag_pixels import _cloth, _shaft, _panels, _background
else:
    from previs_flag_pixels import _cloth, _shaft, _panels, _background


def _samples(mask,image,gray,box,p,direction):
    import cv2
    x,y,r,b = box
    height = b-y
    shoulder = p[5:7,1].mean()
    if p[5:7,2].mean()<.42:
        return
    for tip,w,h,tint,xx,yy in _panels(mask,image,box,shoulder,direction):
        reach = np.c_[xx-tip[0],yy-tip[1]]
        for side,(a,c,beta) in enumerate(p[9:11]):
            if beta<.42 or c<y-.1*height or c>shoulder+.44*height:
                continue
            vector = tip-[a,c]
            length = np.linalg.norm(vector)
            if not .48*height<length<1.53*height:
                continue
            axis = vector/length
            if not .05<direction*axis[0]<.90:
                continue
            across = reach@(axis[::-1]*[-1,1])*direction
            if np.mean(across<.05*height)<.88:
                continue
            strength = _shaft(gray,[a,c],vector)
            if strength<.18:
                continue
            span = -across/length
            away = span>=np.percentile(span,74)
            droop = -np.percentile((reach@axis)[away],95)/length
            yield strength,float(beta),side,tip,axis,length,w,h,tint,np.percentile(span,96),droop


def _series(rows,sign,fps,scale,ids,width):
    from scipy.ndimage import gaussian_filter1d
    if len(rows)<max(9,.53*fps):
        return
    ticks = np.array(sorted(rows))
    strength,conf,side,tips,axes,spans,wide,high,colors,extent,droop = map(np.asarray,zip(*(rows[i]for i in ticks)))
    if (np.sum((strength>.26)&(conf>.55))<max(6,.25*fps)
            or np.median(wide/high)<1.35 or np.median(wide/spans)<.54
            or ticks[-1]-ticks[0]<.88*fps or np.max(np.diff(ticks))>.66*fps
            or ticks[0]-ids[0]>.37*fps or ticks[-1]<ids[0]+.47*len(ids)):
        return
    interval = max(2,len(ticks)//5)
    if sign*(np.median(tips[-interval:,0])-np.median(tips[:interval,0]))<.17*width:
        return
    # The trailing boundary deforms. A rigid rectangular billboard is not fabric.
    if np.ptp(np.percentile(wide/high,[10,90]))<.30:
        return
    normal = (tips[:,0]>.04*width)&(tips[:,0]<.96*width)
    if normal.sum()<max(7,.36*len(ticks)):
        return
    k = np.flatnonzero(normal)
    if np.median(np.linalg.norm(np.diff(tips[k],axis=0),axis=1)/spans[k[:-1]])>.16:
        return
    if ids[-1]-ticks[-1]>.32*fps and (tips[-1,0]-width*.5)*sign<.43*width:
        return
    # Carry the last reliable tilt only once the tip is clipped by the edge.
    profile = []
    for samples in (np.arctan2(axes[:,0],-axes[:,1]),extent,droop):
        curve = np.interp(ids,ticks[k],samples[k])
        profile.append(gaussian_filter1d(curve,max(1,.105*fps),mode='nearest'))
    color = np.median(colors[k],axis=0)
    support = np.bincount(side,weights=conf*strength,minlength=2)
    hand = int(np.argmax(support))
    return dict(sign=int(sign),side=hand,alternate=bool(support.min()>.68*support.max()),first=int(ids[0]),last=int(ids[-1]),
                tilt=profile[0].round(5).tolist(),width_ratio=profile[1].clip(.30,.86).round(4).tolist(),
                droop=float(np.clip(np.median(droop[k]),.24,.58)),
                depth_ratio=float(np.clip(np.median(high[k]/spans[k]),.25,.50)),
                color=''.join('%02X'%int(v)for v in color[::-1]),observed=ticks.tolist(),
                tips=(tips/scale).round(1).tolist(),strength=round(float(np.median(strength)),3))


def _trailing_edge(images,masks,subject,plan,scale,fps):
    """Measure the retreating edge of the same colour once the tip has left the picture."""
    from scipy.ndimage import gaussian_filter1d
    color = np.array(list(bytes.fromhex(plan['color']))[::-1])
    direction = plan['sign']
    first = plan['observed'][-1]
    w = next(iter(images.values())).shape[1]
    if (plan['tips'][-1][0]*scale-w*.5)*direction<.43*w:
        return
    edge = []
    for i in subject['ids']:
        if i<first or i not in masks:
            continue
        x,y,r,b = subject['boxes'][i]*scale
        h = max(b-y,.17*w)
        if ((x+r)*.5-.5*w)*direction<.20*w:
            continue
        top,bottom = max(0,int(y-h)),max(1,int(y-.055*h))
        im = images[i][top:bottom]
        back = masks[i][top:bottom]
        near = np.linalg.norm(im.astype('f')-color,axis=2)<85
        changed = np.max(np.abs(im.astype('f')-back),axis=2)>30
        distance = np.arange(w) if direction<0 else np.arange(w)[::-1]
        values = distance[np.where(near&changed&(distance<.85*h))[1]]
        edge.append((i,np.percentile(values,97) if len(values)>max(8,.002*h*h) else 0))
    if len(edge)<5 or np.median(np.array(edge)[-3:,1])>.035*w:
        return
    ids,px = np.array(edge).T
    cut = gaussian_filter1d(np.interp(np.arange(first,plan['last']+1),ids,px),.10*fps)
    plan['edge_px'] = (cut/scale).round(2).tolist()


def _proposal(rows,sign,fps,scale,subject,width,prefix):
    """Only a measured crop prefix may extend a proven wrist-to-tip grip."""
    ids = subject['ids']
    if not prefix:
        return _series(rows,sign,fps,scale,ids,width)
    from scipy.ndimage import gaussian_filter1d
    markers = np.asarray(prefix['markers'])
    start = prefix['before']
    core = ids[ids>=start]
    if not len(core):
        return
    plan = _series({t:v for t,v in rows.items() if t>=start},sign,fps,scale,core,width)
    if not plan or start<=ids[0]:
        return plan
    offset = start-ids[0]
    x,y,r,b = subject['boxes'][start]
    if b<=y or markers.ndim!=2 or markers.shape[1]!=5 or len(markers)<6:
        return plan
    if (markers[0,0]-ids[0]>.35*fps or start-markers[-1,0]>.40*fps
            or np.max(np.diff(markers[:,0]))>.55*fps):
        return plan
    # In a crowd the lower legs are often covered. The visible box height alone
    # would make the pole and the moving cloth contract with each occlusion.
    span = b-y
    hints = []
    for tick,mx,my,left,right in markers:
        if tick<ids[0] or tick>=start:
            continue
        u,v,w,z = subject['boxes'][int(tick)]
        if z<=v or abs(.5*(u+w)-mx)>.32*span:
            continue
        height = max(z-v,.63*span)
        outward = (right-.5*(u+w) if sign>0 else .5*(u+w)-left)
        tilt = sign*np.arctan2(max(.16*height,outward),.84*height)
        ratio = np.clip((right-left)/height,.16,.86)
        hints.append([tick,tilt,ratio])
    if len(hints)<.58*len(markers):
        return plan
    hints.append([start,plan['tilt'][0],plan['width_ratio'][0]])
    ticks,tilt,ratio = np.asarray(hints).T
    for name,series in (('tilt',tilt),('width_ratio',ratio)):
        values = np.r_[np.interp(ids[:offset],ticks,series),plan[name]]
        plan[name] = gaussian_filter1d(values,.108*fps,mode='nearest').round(5).tolist()
    plan['core'] = start
    plan['first'] = int(ids[0])
    return plan


def _detect(shot,data,cancel):
    import cv2
    try:
        from .previs_frame_continuity import _observations
    except ImportError:
        from previs_frame_continuity import _observations
    n,fps = shot['end']-shot['first'], data['fps']
    if (not 1.35*fps<=n<=18*fps or shot.get('held_props') or shot.get('string_instrument')
            or shot.get('detail_view') or shot.get('vehicle_view') or not shot.get('actors') or not shot.get('camera')):
        return
    folder = Path(shot['camera']).parent.parent
    w,h = data['width'],data['height']
    scale = min(1.,512./max(w,h))
    if not (w>=h and len(shot["actors"])>=3 and (folder/'people.json').is_file()):
        return
    candidates = []
    actors = [a for a in shot['actors'] if len(a.get('source_person_ids',()))==1 and a.get('raw')
              and not a.get('support') and a.get('data') and Path(a['data']).is_file()]
    for s in _observations(folder,actors,n,fps):
        visible = np.flatnonzero((s['boxes'][:,3]-s['boxes'][:,1])>.10*h)
        if len(visible)<.95*fps or np.count_nonzero(s['body'][visible,9:11,2].max(1)>.5)<.7*fps:
            continue
        step = np.median(s['boxes'][visible[-6:],0])-np.median(s['boxes'][visible[:6],0])
        if abs(step)<.18*w or np.median(s['boxes'][visible,1])<.20*h:
            continue
        candidates.append((s,np.sign(step)))
    if not candidates:
        return
    manifest = json.loads((folder/'people.json').read_bytes())
    prefixes = {str(t['id']):t['carrier_prefix'] for t in manifest.get('tracks',()) if t.get('carrier_prefix')}
    if abs(float(manifest.get('fps',fps))-fps)>.05:
        prefixes.clear()
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    images = {}
    repeat = set(shot.get('repeated_exposures',()))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.05:
            return
        for i in range(n):
            if i%12==0:
                cancel()
            if not cap.grab():
                return
            if i in repeat or i%max(1,round(fps/16)):
                continue
            ok,im = cap.retrieve()
            if not ok:
                return
            images[i] = cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
    if len(images)<12:
        return
    masks = _background(images)
    reports = []
    for subject,sign in candidates:
        rows = {}
        for i in subject['ids']:
            if i not in masks:
                continue
            cancel()
            im = images[i]
            p = subject['body'][i].copy()
            p[:,:2] *= scale
            results = list(_samples(_cloth(im,masks[i]),im,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),
                                    subject['boxes'][i]*scale,p,sign))
            if results:
                rows[int(i)] = max(results,key=lambda k:k[0]*k[1])
        source = str(subject['actor']['source_person_ids'][0])
        plan = _proposal(rows,sign,fps,scale,subject,round(w*scale),prefixes.get(source))
        if plan:
            plan.update(actor=str(subject['actor']['id']),source=source)
            _trailing_edge(images,masks,subject,plan,scale,fps)
            reports.append(plan)
    if len(reports)==1:
        return reports[0]


def collect(data,cancel,retake=None):
    for shot in data['shots']:
        if retake and str(shot['id'])!=str(retake):
            continue
        shot.pop('carried_flag',None)
        plan = _detect(shot,data,cancel)
        if plan:
            shot['carried_flag'] = plan
