"""Recover compact rectilinear grips only for cropped paired wrists."""
import numpy as np


def _candidates(people,width,height,fps):
    out = []
    for person in people:
        j = person['pose']
        if not np.isfinite(j).all():
            continue
        wrists = j[:,9:11]
        visible = wrists[:,:,2].min(1)>.46
        if visible.sum()<.50*fps:
            continue
        high = abs(wrists[:,0,1]-wrists[:,1,1])>.155*height
        side = 1. if np.median(wrists[visible,:,0])>.5*width else -1.
        edge = (wrists[:,:,0]-.5*width)*side>.33*width
        both = visible&high&edge.all(1)
        if (both.sum()<.50*fps or np.sum((j[both,5:7,2]>.45).all(1))>.08*both.sum() or
                np.any(j[both,11:17,2]>.58)):
            continue
        order = np.sign(np.median(wrists[both,1,1]-wrists[both,0,1]))
        if np.mean((wrists[both,1,1]-wrists[both,0,1])*order>0)<.90:
            continue
        out.append((person,side,int(order)))
    return out


def _rects(image,side):
    import cv2
    grey = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w = grey.shape
    scale = min(1.,580./h)
    x0,x1 = (int(.63*w),w) if side>0 else (0,int(.37*w))
    patch = cv2.resize(grey[:,x0:x1],None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    hh = patch.shape[0]
    finder = cv2.MSER_create(4,max(16,round(.0018*hh*hh)),round(.048*hh*hh),.16,.4)
    regions,_ = finder.detectRegions(patch)
    for pts in regions:
        (x,y),(a,b),angle = cv2.minAreaRect(pts)
        short,long = sorted((a,b))
        if not .037*hh<short<.18*hh or not 1.55*short<long<2.36*short or len(pts)<.855*short*long:
            continue
        samples = patch[pts[:,1],pts[:,0]]
        if np.ptp(np.percentile(samples,[10,90]))>40:
            continue
        theta = np.deg2rad(angle+90.*(b>a))
        ray = np.array([np.cos(theta),np.sin(theta)])
        if abs(ray[1])<.74:
            continue
        ray *= np.sign(ray[1])
        # An interior contrast spot near the short end distinguishes a
        # compact device from an empty wall or window patch.
        center = np.array([x,y])-.324*long*ray
        radius = max(2,int(short*.20))
        cx,cy = np.round(center).astype(int)
        tile = patch[max(0,cy-radius):cy+radius+1,max(0,cx-radius):cx+radius+1]
        contrast = np.abs(tile.astype(float)-np.median(samples))
        marker = float((contrast>46).sum()>=2)
        yield np.array([x0+x/scale,y/scale,short/scale,long/scale,*ray,marker])


def _sequence(samples,person,side,order,wh,fps):
    wrist = person['pose'][:,9:11]
    step = max(1,round(fps/13.))
    chosen = []
    width,height = wh
    for i,options in samples.items():
        if wrist[i,:,2].max()<.40 or not options:
            continue
        row = wrist[i,::order]
        anchor = row[:,2]>.40
        best = np.inf
        tip = None
        for spot in options:
            x,y,short,long,u,v,mark = spot
            delta = (row[:,:2]-[x,y])/long
            axial = delta@[u,v]
            outward = side*(delta@[v,-u])
            bound = anchor & (abs(axial)<1.74)&(outward>-.5)&(outward<1.65)
            if not bound.any():
                continue
            close = (np.abs(axial-[-1.,1.])<.74)&bound
            if not close.any():
                continue
            score = abs(short/long-.5)+.08*np.linalg.norm(delta[close],axis=1).mean()-.075*mark
            if chosen:
                last = chosen[-1]
                score += .14*np.linalg.norm(spot[:2]-last[1:3])/long+.40*abs(np.log(long/last[4]))
            if score<best:
                best = score
                tip = [i,*spot,int(close.all())]
        if tip:
            chosen.append(tip)
    if len(chosen)<.43*fps/step:
        return
    raw = np.array(chosen)
    split = np.flatnonzero((np.diff(raw[:,0])>max(4*step,.23*fps))|
                           (np.linalg.norm(np.diff(raw[:,1:3],axis=0),axis=1)>raw[:-1,4]*.97))+1
    run = max(np.split(raw,split),key=lambda r:r[:,8].sum())
    if (len(run)*step<.75*fps or run[:,8].sum()*step<.42*fps or np.mean(run[:,7])<.52
            or np.ptp(run[:,1])<.72*np.median(run[:,4]) or
            np.ptp(np.quantile(run[:,4],[.10,.90]))>.22*np.median(run[:,4])):
        return
    return dict(actor=str(person['actor']),side=int(side),order=int(order),
                samples=np.round(run[:,:7],4).tolist(),paired=int(run[:,8].sum()))


def _extend(plan,images):
    """Use the observed surface colour only within short boundary margins."""
    import cv2
    rows = plan['samples']
    for end in (0,-1):
        first,x,y,short,long,ux,uy = rows[end]
        anchor = int(first)
        if anchor not in images:
            continue
        patch,base = images[anchor]
        x -= base
        radius = max(2,int(short*.18))
        swatch = patch[max(0,int(y)-radius):int(y)+radius,max(0,int(x)-radius):int(x)+radius]
        if not swatch.size:
            continue
        color = np.median(swatch,axis=(0,1))
        i = anchor
        while True:
            i += -1 if end==0 else 1
            if i not in images:
                break
            photo,origin = images[i]
            match = np.linalg.norm(photo.astype('f')-color,axis=2)<34.
            contours,_ = cv2.findContours(match.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            options = []
            for c in contours:
                (u,v),(a,b),angle = cv2.minAreaRect(c)
                small,big = sorted((a,b))
                dist = np.hypot(u-x,v-y)
                if (not .42*short<small<1.34*short or not .68*long<big<1.25*long or
                        dist>.61*long or cv2.contourArea(c)<.54*small*big):
                    continue
                theta = np.deg2rad(angle+90.*(b>a))
                axis = np.array([np.cos(theta),np.sin(theta)])
                align = axis@[ux,uy]
                if abs(align)<.76:
                    continue
                options.append((dist,u,v,*(axis*np.sign(align))))
            if not options:
                break
            _,x,y,ux,uy = min(options)
            sample = [i,x+origin,y,short,long,ux,uy]
            if end==0:
                rows.insert(0,sample)
            else:
                rows.append(sample)


def observe(data,shot,people,images,cancel):
    if data.get('held_prop_mode')!='AUTO' or data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED':
        return
    w,h = data['width'],data['height']
    fps = data['fps']
    candidates = _candidates(people,w,h,fps)
    if len(candidates)!=1:
        return
    owner,side,order = candidates[0]
    visible = np.flatnonzero(owner['pose'][:,9:11,2].max(1)>.40)
    step = max(1,round(fps/13.))
    indices = set(range(visible[0],visible[-1]+1,step))|{visible[-1]}
    actor = next(a for a in shot['actors'] if str(a['id'])==owner['actor'])
    if not actor.get('data') or len(actor.get('source_person_ids',()))!=1:
        return
    with np.load(actor['data']) as arrays:
        indices_actor = arrays['indices']
        if not len(indices_actor) or np.any(np.diff(indices_actor)!=1):
            return
        start,stop = map(int,indices_actor[[0,-1]])
    if (stop-start)>12*fps or stop<=start or h<80:
        return
    edge = min(round(.34*fps),int(9400000/(.36*w*h)))
    margins = set(range(start,start+edge+1))|set(range(stop-edge,stop+1))
    stamps = {int(i) for i in indices|margins if start<=i<=stop}
    samples,tails = {},{}
    x0,x1 = (int(.63*w),w) if side>0 else (0,int(.37*w))
    for i,image in images(data,shot['first'],stamps,cancel):
        if image.shape[:2]!=(h,w):
            return
        if i in indices:
            samples[i] = list(_rects(image,side))
        if i in margins:
            tails[i] = image[:,x0:x1].copy(),x0
    result = _sequence(samples,owner,side,order,(w,h),fps)
    if result:
        _extend(result,tails)
        if result['samples'][0][0]==start and result['samples'][-1][0]==stop:
            return result
