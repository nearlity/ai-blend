"""Recover a moving field of view from static landmarks independently of the cast."""
import math
import re

import numpy as np


def _smooth(values,width):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(values,float),max(.5,width),axis=0,mode='nearest')


def _lines(gray):
    import cv2
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return np.empty((0,4))
    return lines.reshape(-1,4).astype(float)


def _step(old,new,mask,focal):
    """Robust background flow around the optical axis. Never track through a cut."""
    import cv2
    h,w = old.shape
    p = cv2.goodFeaturesToTrack(old,290,.002,5,mask=mask,blockSize=5)
    if p is None or len(p)<8:
        return
    a,ok,error = cv2.calcOpticalFlowPyrLK(old,new,p,None,winSize=(23,23),maxLevel=4)
    b,back,_ = cv2.calcOpticalFlowPyrLK(new,old,a,None,winSize=(23,23),maxLevel=4)
    valid = ((ok & back).ravel()>0)&(error.ravel()<33.)
    valid &= np.linalg.norm(b-p,axis=2).ravel()<1.8
    p,a = p[valid,0].astype(float),a[valid,0].astype(float)
    if len(a)<7:
        return
    mat,keep = cv2.estimateAffinePartial2D(p,a,ransacReprojThreshold=2.2)
    if mat is None or keep.sum()<max(6,len(p)*.26):
        return
    keep = keep.ravel().astype(bool)
    p,a = p[keep],a[keep]
    delta = a-p
    # Estimate small rotations in pixel coordinates. A zoom would otherwise
    # amplify the pan near the edge of a moderately wide image.
    origin = np.array([w,h])*.5
    xy = ((p+a)*.5-origin)/focal
    x,y = xy.T
    dx = np.median(delta[:,0]/(1+x*x))
    dy = np.median(delta[:,1]-x*y*dx)
    roll = math.atan2(mat[1,0],mat[0,0])
    if np.ptp(x)<.17 or np.ptp(y)<.065:
        roll = 0.
    else:
        # Regress the residual rotation after accounting for perspective.
        d = delta-np.array([(1+x*x)*dx+x*y*dy,x*y*dx+(1+y*y)*dy]).T
        c = p-p.mean(0)
        roll = np.clip(np.sum(d[:,1]*c[:,0]-d[:,0]*c[:,1])/max(1.,np.sum(c*c)), -.022,.022)
        dx = np.median((delta[:,0]+roll*focal*y-x*y*dy)/(1+x*x))
        dy = np.median((delta[:,1]-roll*focal*x-x*y*dx)/(1+y*y))
    if abs(dx)>.20*w or abs(dy)>.20*h or not np.isfinite([dx,dy,roll]).all():
        return
    return float(dx),float(dy),float(roll),int(len(a))


def _images(data,shot,cancel):
    if __package__:
        from .previs_prop_observation import _images as images
    else:
        from previs_prop_observation import _images as images
    import cv2
    scale = min(1.,560/data['width'])
    for i,im in images(data,shot['first'],set(range(shot['end']-shot['first'])),cancel):
        if scale<1.:
            im = cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        yield i,im


def _flow(data,shot,focal,cancel,extract):
    import cv2
    total = shot['end']-shot['first']
    if total<5 or total>data['fps']*28:
        return
    old = None
    steps = np.zeros((total,4))
    for i,im in _images(data,shot,cancel):
        gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        h,w = gray.shape
        if old is not None:
            step = _step(old,gray,mask,focal*w/data['width'])
            if step:
                steps[i] = step
        mask = np.full_like(gray,255)
        for row in shot['stage_roles']['actors']:
            if row['first']<=shot['first']+1+i<=row['last']:
                box = np.array(row['box'])*w/data['width']
                x,y,r,b = (box+np.array([-.06,-.03,.06,.03])*[w,h,w,h]).astype(int)
                mask[max(0,y):b,max(0,x):r] = 0
        extract(i,im,gray)
        old = gray
    if old is None or i!=total-1:
        return
    reliable = np.flatnonzero(steps[:,3])
    if len(reliable)<max(3,.45*total):
        return
    steps[:,:2] *= data['width']/w
    for col in range(3):
        steps[1:,col] = np.interp(np.arange(1,total),reliable,steps[reliable,col])
    return steps

def _arch(gray):
    """Crossbeam between two cable fans and slope of the nearer mast."""
    h,w = gray.shape
    seg = _lines(gray)
    if len(seg)<16:
        return
    p,r = np.split(seg,2,axis=1)
    length = np.linalg.norm(r-p,axis=1)
    links = np.stack((p,r),axis=1)
    spans = []
    for pair in links[(length>.10*w)&(length<.46*w)]:
        a,b = pair[np.argsort(pair[:,0])]
        if (a[0]<.06*w or b[0]>.94*w or abs(b[1]-a[1])>.18*h
                or not .05*h<min(a[1],b[1])<.62*h or abs(b[0]-a[0])<.1*w):
            continue
        # Require many distinct rays passing through both tower caps.
        fans = []
        for pt in (a,b):
            d = np.linalg.norm(links-pt,axis=2)
            strong = (length>.24*h)&(d.min(1)<.155*h)
            far = links[np.arange(len(links)),d.argmax(1)]-pt
            angles = np.arctan2(far[strong,1],far[strong,0])
            fans.append((int(strong.sum()),len(np.unique(np.round(angles/.18)))))
        if min(x for x,_ in fans)>=4 and min(y for _,y in fans)>=3:
            spans.append((sum(math.log(x)*y for x,y in fans),a,b))
    if not spans:
        return
    score,left,right = max(spans,key=lambda row:row[0])
    direct = (right-left)/np.linalg.norm(right-left)
    up = np.array([direct[1],-direct[0]])
    # A line through the pier intersects the vertical vanishing line
    # through the principal point. Roll is known from the crossbeam.
    values = []
    for sign,end in ((-1,left),(1,right)):
        u,v = (end-[w*.5,h*.5])@direct,(end-[w*.5,h*.5])@up
        if np.sign(u)!=sign or abs(u)<.055*w:
            continue
        d = np.linalg.norm(links-end,axis=2)
        far = links[np.arange(len(links)),d.argmax(1)]-end
        x = sign*(far@direct)
        y = -(far@up)
        ids = np.flatnonzero((d.min(1)<.20*h)&(length>.28*h)&(x>.035*w)&(y>.12*h))
        if len(ids):
            # The exterior edge bounds the shaft; fan cables run inside it.
            values.append((v+abs(u)*np.quantile(y[ids]/x[ids],.22))/w)
    if not values:
        return
    return [*((left+right)*.5/[w,h]),np.linalg.norm(right-left)/w,
            math.atan2(-direct[1],direct[0]),min(values)]


def _corridor(gray):
    """Fit a receding ribbon in low-texture bright terrain. Return its measured edges."""
    import cv2
    h,w = gray.shape
    img = gray.astype(np.float32)
    k = (7,7)
    std = np.sqrt(np.maximum(0,cv2.blur(img*img,k)-cv2.blur(img,k)**2))
    threshold = np.percentile(gray,82)*.77
    mask = ((std<6)&(gray>threshold)).astype('uint8')
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((13,5),np.uint8))
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((9,16),np.uint8))
    count,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for k,(x,y,xw,yh,area) in enumerate(stats[1:],1):
        if area<w*h*.06 or y+yh<h*.65 or yh<.28*h:
            continue
        path = []
        for j in range(y,y+yh, max(2,h//65)):
            ids = np.flatnonzero(labels[j]==k)
            if not len(ids):
                continue
            a,b = ids[0],ids[-1]
            if a<.02*w or b>.98*w or (len(path)>8 and b-a>(path[-1][2]-path[-1][1])*1.40):
                break
            path.append([j,a,b])
        if len(path)<8:
            continue
        points = np.array(path,dtype=float)/[h,w,w]
        size = points[:,2]-points[:,1]
        if (np.ptp(points[:,0])<.28 or np.median(size[-4:])<.22
                or np.median(size[-4:])<1.36*np.median(size[:4])):
            continue
        points[:,1] -= .01
        points[:,2] += .01
        points = points[np.linspace(max(1,int(len(points)*.09)),len(points)-1,8).astype(int)]
        candidates.append((area,points.round(5).tolist()))
    return max(candidates)[1] if candidates else None


def _landmarks(im):
    """Sample coloured delineators above pale ground and distinct dark side structures."""
    import cv2
    h,w = im.shape[:2]
    b,g,r = cv2.split(im.astype(np.float32))
    warm = ((r>g*1.65+6)&(r>b*1.15)&(r>35)).astype(np.uint8)
    poles = []
    for x in range(w//24,w-w//24,max(1,w//14)):
        rows = np.flatnonzero(warm[:,max(0,x-2):x+3].sum(1)>=3)
        if len(rows)<3:
            continue
        y = rows[-1]
        if .1*h<y<.94*h and np.mean(g[y+3:y+int(.07*h),x])>110:
            poles.append([round(x/w,5),round(y/h,5)])
    cold = ((b>r*1.35+6)&(b>g*1.16)&(b>45)).astype(np.uint8)
    cold = cv2.morphologyEx(cold,cv2.MORPH_CLOSE,np.ones((9,7),np.uint8))
    _,_,stats,_ = cv2.connectedComponentsWithStats(cold)
    blocks = [(int(a),[round((x+l*.5)/w,5),round(y/h,5),round(l/w,5),round(m/h,5)])
              for x,y,l,m,a in stats[1:]
              if .043*w<l<.32*w and .13*h<m and .04*h<y and a>.36*l*m]
    return poles,max(blocks)[1] if blocks else None


def _portrait(shot,w,h,fps,pan):
    """Follow the head through a turn, then allow a real exit at the image edge."""
    if __package__:
        from .previs_source_joints import observations
    else:
        from previs_source_joints import observations
    pose = observations(shot,shot['actors'][0],(w,h),fps)
    if pose is None:
        return
    nose,left,right = pose[:,:3].transpose(1,0,2)
    eyes = (left[:,:2]+right[:,:2])*.5
    span = np.linalg.norm(left[:,:2]-right[:,:2],axis=1)
    ids = np.flatnonzero((np.min(pose[:,:3,2],axis=1)>.38)&(span>.014*w))
    if len(ids)<max(6,.18*len(pose)):
        return
    size = float(np.quantile(span[ids],.68))
    if size<.108*h or size>.48*h:
        return
    row = shot['stage_roles']['actors'][0]
    last = min(len(pan)-1,row['last']-shot['first']-1)
    if last>=len(pan)-fps*.12 or abs(eyes[ids[-1],0]/w-.5)<.17:
        return
    side = 1 if eyes[ids[-1],0]>.5*w else -1
    if (pan[-1,0]-pan[ids[-1],0])*side<.26*w:
        return
    yaw = np.arcsin(np.clip((nose[:,0]-eyes[:,0])/(.53*size),-1.,1.))
    yaw = np.sign(yaw)*np.maximum(abs(yaw),np.arccos(np.clip(span/size,0.,1.))*.68)
    x = eyes[:,0]-.70*size*np.sin(yaw)
    y = eyes[:,1]+.27*size
    values = np.column_stack([x/w,y/h,span/h,yaw])[ids]
    values[:,2] = np.clip(values[:,2],.94*size/h,1.08*size/h)
    values[:,2] *= 1.26
    # Once both eyes leave view, integrate outgoing displacement. Do not
    # snap to the remaining cheek or re-centre in the unoccupied frame.
    limit = last+max(1,round(.20*fps))
    limit = min(limit,len(pan)-1)
    end = .5+side*(.5+2.8*size/w)
    points = np.vstack([values,[end,values[-1,1],size*1.26/h,values[-1,3]]])
    seq = np.arange(limit+1)
    arr = np.stack([np.interp(seq,np.r_[ids,limit],col) for col in points.T],axis=1)
    return _smooth(arr,.052*fps).round(6).tolist()


def prepare(data,shot,info,cancel):
    """Accept only visually confirmed empty bridges or outdoor snow runs."""
    stage = shot.get('stage_roles') or {}
    rows = stage.get('actors',[])
    layout = (info or {}).get('layout') or {}
    if (stage.get('kind')!='unknown' or len(rows)>1 or len(shot.get('actors',()))!=len(rows)
            or shot.get('held_props') or data.get('preserve_existing_cast')
            or data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or any(data.get('cast_signature') or ()) or not data.get('include_blockout')
            or layout.get('setting')!='outdoor'):
        return False
    words = ' '.join(map(str,layout.get('landmarks',()))).lower()
    first,last = shot['first']+1,shot['end']
    total = last-first+1
    w,h,fps = data['width'],data['height'],data['fps']
    if total<5 or total>28*fps or w<h:
        return False
    plan = dict(actor=rows[0]['actor'] if rows else '',
                review_frames=sorted(set((first,(first+last)//2,last))))
    if not rows and re.search(r'\b(bridge|pylons?|viaduct)\b|桥',words):
        import cv2
        anchors = [(i,_arch(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)))
                   for i,im in _images(data,shot,cancel)]
        valid = [(i,x) for i,x in anchors if x is not None]
        if len(valid)<max(.62*total,5):
            return False
        ids,poses = zip(*valid)
        if max(np.std(poses,axis=0)[:3])>.078:
            return False
        from scipy.ndimage import median_filter
        seq = np.stack([np.interp(np.arange(total),ids,col) for col in np.array(poses).T],axis=1)
        seq[:,4] = np.clip(seq[:,4],.095,1.28)
        seq = _smooth(median_filter(seq,size=(5,1),mode='nearest'),fps*.14)
        plan.update(kind='cable_span',focal=w*.83,beam=seq.round(6).tolist())
    elif re.search(r'\b(snow\w*|ski\w*)\b|雪',words):
        portrait = rows and stage.get('view')=='portrait'
        if rows and not portrait:
            x,y,r,b = rows[0]['box']
            if (x>.05*w and r<.95*w) or r-x>.28*w:
                return False
        rails,blocks,paths = [],[],[]
        def extract(i,im,gray):
            if not i or i%max(1,round(fps/10))==0:
                poles,block = _landmarks(im)
                if len(poles)>2:
                    rails.extend([[i,*p] for p in poles])
                if block:
                    blocks.append([i,*block])
                if not portrait and len(paths)<3:
                    paths.append(_corridor(gray))
        focal = w*(1.50 if portrait else 1.12)
        steps = _flow(data,shot,focal,cancel,extract)
        if steps is None:
            return False
        pan = _smooth(steps[:,:3].cumsum(0),.032*fps)
        pan -= pan[0]
        if portrait:
            if np.ptp(pan[:,0])<.62*w or len(rails)<10:
                return False
            head = _portrait(shot,w,h,fps,pan)
            if not head:
                return False
            plan.update(kind='ridge_pan',head=head,rails=rails)
            plan['review_frames'] += [rows[0]['last'],first+int(np.argmax(abs(steps[:,0])))]
        else:
            valid = [p for p in paths if p]
            if len(valid)<2 or np.ptp(pan[:,0])>.30*w or np.ptp(pan[:,1])>.27*h:
                return False
            edges = np.median(valid,axis=0)
            plan.update(kind='ramp',edges=edges.round(5).tolist(),down=bool(edges[0,0]<.31))
        plan.update(pan=pan.round(5).tolist(),focal=focal,blocks=blocks)
    else:
        return False
    shot['view_motion'] = plan
    return True


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_view_motion_scene as scenery
    return scenery.install(scene,shot,actors,cam,w,h,fps)
