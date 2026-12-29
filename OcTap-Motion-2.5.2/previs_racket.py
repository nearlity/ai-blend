"""Evidence for tennis demonstrations. Worker side only, except install().

Coordinates in the shot record refer to the original image, positive y down.
A racket basis is expressed in (image right, image down, towards camera).
"""
from pathlib import Path
import re

import numpy as np


def _tennis(info):
    text = ' '.join(str(info.get(k, '')) for k in ('subjects','held_items','entities','layout'))
    text = text.lower().replace('_',' ')
    return bool(re.search(r'\btennis\b|网球', text) and re.search(r'\brac(?:k|qu)ets?\b|球拍|网拍', text))


def _poses(shot, row, n):
    actor = shot['actors'][row['segment']]
    if not actor.get('data') or len(row.get('tracks',())) != 1:
        return
    track = str(row['tracks'][0])
    if not track.isdigit():
        return
    path = Path(actor['data']).parent.parent / f'person-{track}-source-pose.npz'
    try:
        with np.load(path, allow_pickle=False) as archive:
            points = archive['keypoints'][:n].copy()
    except (ValueError,KeyError,OSError):
        return
    if points.shape == (n,17,3) and np.isfinite(points).all():
        return points


def _motion(points, fps):
    from scipy.ndimage import gaussian_filter1d
    xy = points[:,5:11,:2].astype(float)
    for j in range(xy.shape[1]):
        good = np.flatnonzero(points[:,5+j,2]>.33)
        if len(good) < 2:
            return
        for k in range(2):
            xy[:,j,k] = np.interp(np.arange(len(xy)),good,xy[good,j,k])
    return gaussian_filter1d(xy, max(.6,.032*fps), axis=0, mode='nearest')


def _diameter(row, pose):
    # Body-height calibration for full figures, upper-arm baseline in inserts.
    if row['evidence']['feet_ratio']>.48:
        return (row['box'][3]-row['box'][1])*.195
    return np.percentile(np.linalg.norm(pose[:,:2]-pose[:,2:4],axis=2),80)*1.37


def _yellow(image, d):
    import cv2
    b,g,r = image.astype(np.float32).transpose(2,0,1)
    mask = (np.minimum(r,g)>156) & (np.minimum(r,g)>b+31) & (r<g+23)
    _,_,boxes,centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [(float(x),float(y),float(min(a,b))) for (_,_,a,b,area),(x,y) in zip(boxes[1:],centers[1:])
            if .072*d<=min(a,b) and max(a,b)<1.1*d and max(a,b)<3*min(a,b)
            and area>.009*d*d and area>.29*a*b]


def _flight(blobs, wrists, d, fps):
    # Link a compact moving component from the striking zone. A painted line,
    # stationary practice ball or a yellow shirt cannot launch a flight.
    tracks = []
    for i,group in enumerate(blobs):
        for x,y,size in group:
            best = None
            for j,t in enumerate(tracks):
                ti,tx,ty,ts = t[-1]
                gap = i-ti
                if not 0<gap<=max(2,round(fps*.11)):
                    continue
                speed = np.hypot(x-tx,y-ty)/gap
                if speed > d*50/fps or not .32<size/ts<3.3:
                    continue
                vx = vy = 0.
                if len(t)>1:
                    k,px,py,_ = t[-2]
                    vx,vy = (tx-px)/(ti-k),(ty-py)/(ti-k)
                cost = np.hypot(x-tx-gap*vx*.68,y-ty-gap*vy*.68)+abs(size-ts)+gap*.07*d
                if best is None or cost<best[0]:
                    best = cost,j
            if best:
                tracks[best[1]].append((i,x,y,size))
            elif np.min(np.linalg.norm(wrists[i]-[x,y],axis=1))<d*1.55:
                tracks.append([(i,x,y,size)])
    for trace in sorted(tracks,key=len,reverse=True):
        if len(trace) < max(5,fps*.22):
            continue
        path = np.asarray(trace)
        if np.linalg.norm(np.ptp(path[:,1:3],axis=0))<2.1*d:
            continue
        # Allow individual duplicate video exposures, reject wandering noise.
        delta = np.diff(path[:,1:3],axis=0)
        if np.count_nonzero(np.linalg.norm(delta,axis=1)>.045*d)<max(4,.38*len(trace)):
            continue
        if np.sum(np.linalg.norm(delta,axis=1))>2.7*np.linalg.norm(np.ptp(path[:,1:3],axis=0)):
            continue
        return path.round(2).tolist()
    return []


def _oval():
    phase = np.linspace(0,2*np.pi,24,endpoint=False)
    return np.stack((np.r_[1.22+.48*np.cos(phase),.26,.45,.62],
                     np.r_[.40*np.sin(phase),0.,0.,0.]),axis=1).astype(np.float32)


def _templates(close):
    # Project a rigid oval, including foreshortening and independent face roll.
    # Samples include both shoulders of the rim and the throat.
    a,b,c = np.meshgrid(np.arange(0,360,12),[0,32,53,68,80,88],
                        np.arange(0,180,15),indexing='ij')
    a,b,c = np.radians(np.vstack([v.ravel() for v in (a,b,c)])).astype(np.float32)
    ca,sa,cb,sb = np.cos(a),np.sin(a),np.cos(b),np.sin(b)
    axis = np.stack((ca*cb,sa*cb,sb),1)
    across = (np.stack((-sa,ca,sa*0),1)*np.cos(c[:,None])
              + np.stack((-sb*ca,-sb*sa,cb),1)*np.sin(c[:,None]))
    local = _oval()
    basis = np.stack([axis,across],1)
    offset = local @ basis
    # Motion towards the camera makes the rim larger than the same object
    # held against the chest. The throat may itself be the support point.
    offsets = [offset[:,:,:2]*(1.+(.27 if close else .06)*offset[:,:,2:3])]
    if close:
        offsets.append((offset[:,:,:2]-.42*axis[:,None,:2])*(1.+.1*offset[:,:,2:3]))
        basis = np.concatenate([basis,basis])
    return basis, np.concatenate(offsets)


def _response(image, d, reference):
    import cv2
    shade = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    level = shade.astype(np.float32)
    size = int(max(1,round(d*.054)))*2+1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
    contrast = cv2.dilate(shade,kernel).astype(np.float32)-level
    # Dark graphite and specular highlights. Penalise skin and broad garments.
    neutral = np.clip(1.35-np.ptp(image,axis=2).astype(np.float32)/54,.06,1)
    feature = np.clip(contrast/73,0,1)*neutral*np.clip((179-level)/82,0,1)
    if reference is not None:
        feature *= .33+.67*np.clip(cv2.absdiff(shade,reference).astype(float)/34,0,1)
    return cv2.GaussianBlur(cv2.dilate(feature,np.ones((3,3),np.uint8)),(0,0),max(.62,d*.016))


def _score(field, grip, offsets, d):
    import cv2
    xy = offsets*d+grip.astype(np.float32)
    # OpenCV remap uses 16-bit dimensions. All coordinates are image-local.
    q = cv2.remap(field,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    rim = q[:,:24].reshape(len(q),6,4).mean(2)
    # Avoid spuriously fitting just one point on an arm or a court line.
    return .7*rim.mean(1)+.18*np.sort(rim,axis=1)[:,1:4].mean(1)+.12*q[:,24:].mean(1)


def _grips(pose, d):
    delta = pose[:,4:]-pose[:,2:4]
    length = np.linalg.norm(delta,axis=2,keepdims=True)
    return pose[:,4:]+delta*np.minimum(.5,.19*d/np.maximum(1.,length))



def _unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-6)


def _court_balls(image,d):
    """Look for separated, shadowed balls and long crossing court markings."""
    import cv2
    h,w = image.shape[:2]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    b,g,r = image.astype(np.float32).transpose(2,0,1)
    yellow = (np.minimum(r,g)>155)&(np.minimum(r,g)>b+23)&(r<g+19)
    _,_,boxes,centers = cv2.connectedComponentsWithStats(yellow.astype(np.uint8))
    balls = []
    pad = max(2,round(.18*d))
    for (x,y,a,k,area),point in zip(boxes[1:],centers[1:]):
        if (y<.30*h or min(a,k)<.055*d or max(a,k)>.32*d or max(a,k)>2.2*min(a,k)
                or area<.32*a*k or min(x,y,w-x-a,h-y-k)<pad):
            continue
        patch = gray[y-pad:y+k+pad,x-pad:x+a+pad]
        level = np.median(patch)
        if (patch.std()<25 and gray[y:y+k,x:x+a].max()>level+16
                and gray[y+k:y+k+pad,x:x+a].min()<level-18):
            balls.append(point)
    if len(balls)<2 or np.linalg.norm(np.ptp(balls,axis=0))<.27*d:
        return False
    # Distinguish the painted lines from yellow hardware on a busy tabletop.
    width = max(3,round(.032*h)|1)
    top = cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((width,width),np.uint8))
    paint = ((top>19)&(np.minimum(r,g)>168)).astype(np.uint8)
    paint[:round(.30*h)] = 0
    lines = cv2.HoughLinesP(paint,1,np.pi/360,max(12,round(.05*w)),
                             minLineLength=.28*w,maxLineGap=max(2,round(.013*w)))
    if lines is None:
        return False
    directions = _unit(lines[:64,0,2:]-lines[:64,0,:2])
    return bool(np.min(np.abs(directions@directions.T))<.986)


def _moving_racket(track,images,fields,scale,close,fps,cancel):
    """Require measured shaft and rim motion independent of the camera.

    The appearance fit can lock to a nearby instrument, case or printed oval.
    Compare the image motion at the proposed rim and throat with the wrist,
    compensating for camera drift from a spread of background points.
    """
    import cv2
    q = np.asarray(track['samples'])
    d = track['diameter']*scale
    grip = q[:,1:3]*scale
    basis = q[:,3:9].reshape(-1,2,3)
    pos = _oval()@basis
    offsets = pos[:,:,:2]*(1.+(.27 if close else .06)*pos[:,:,2:3])
    offsets -= .42*q[:,9,None,None]*basis[:,0,None,:2]
    points = (grip[:,None,:]+d*offsets).astype(np.float32)
    center = points[:,:24].mean(1)
    valid = np.zeros(len(points),dtype=bool)
    for i in np.flatnonzero(np.linalg.norm(center-grip,axis=1)>.40*d):
        samples = points[i]
        inside = .55*samples[:24]+.45*center[i]
        values = cv2.remap(fields[i],np.vstack((samples,inside))[None],None,cv2.INTER_LINEAR)[0]
        # A saturated patch inside a solid object is not an open string bed.
        valid[i] = (np.count_nonzero(values[:24]>.29)>=11 and values[:24].mean()>.30
                    and values[24:27].mean()>.15 and values[27:].mean()<.83)
    h,w = fields[0].shape
    grid = np.mgrid[.04:.97:8j,.04:.97:5j].reshape(2,-1).T*[w,h]
    lag = max(1,round(.10*fps))
    observed = []
    for i in np.flatnonzero(valid[:-lag]&valid[lag:]):
        cancel()
        j = i+lag
        if q[i,0]!=q[j,0]:
            continue
        pts = np.vstack([points[i],grid]).astype(np.float32)
        ends,status,_ = cv2.calcOpticalFlowPyrLK(cv2.cvtColor(images[i],cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(images[j],cv2.COLOR_BGR2GRAY),pts,None,winSize=(15,15),maxLevel=2)
        if ends is None:
            continue
        ok = status.ravel().astype(bool)
        if ok[27:].sum()<8 or ok[:24].sum()<12 or ok[24:27].sum()<2:
            continue
        flow = ends-pts
        drift = np.median(flow[27:][ok[27:]],axis=0)
        motion = grip[j]-grip[i]-drift
        length = np.linalg.norm(motion)
        if length<.045*d:
            continue
        direction = motion/length
        rim = flow[:24][ok[:24]]-drift
        shaft = flow[24:27][ok[24:27]]-drift
        # Allow the rim to rotate while the hand translates. Require a
        # majority of the measured arc to move along the hand's bearing.
        if (np.median(shaft@direction)>.3*length and np.mean(rim@direction>.15*length)>=.50
                and _unit(np.median(rim,axis=0))@direction>.55):
            observed.append(i)
            if len(observed)>=max(3,round(.10*fps)) and observed[-1]-observed[0]>=lag:
                return True
    return False


def _physical_support(track,images,fields,scale,close,ball,fps,cancel):
    d = track['diameter']*scale
    grip = np.asarray(track['samples'])[:,1:3]*scale
    if np.linalg.norm(np.ptp(grip,axis=0))<.20*d:
        return False
    if ball:
        flight = np.asarray(ball)
        distance = np.linalg.norm(flight[:,1:3]-grip[flight[:,0].astype(int)],axis=1)
        if distance[0]<1.55*d and np.count_nonzero(distance>1.75*d)>=3:
            return True
    if not close:
        views = np.linspace(0,len(images)-1,3,dtype=int)
        if sum(_court_balls(images[i],d) for i in views)>=2:
            return True
    return _moving_racket(track,images,fields,scale,close,fps,cancel)


def _handedness(info, pose, d, ball, close, fields, grips, off):
    """Hand-off requires observed convergence; a semantic label alone is noisy."""
    hints = [a.get('hand') for a in info.get('held_items',()) if _tennis(dict(held_items=[a]))]
    chosen = int(not hints or hints[0]!='left')
    if not hints:
        movement = np.linalg.norm(np.ptp(grips,axis=0),axis=1)
        chosen = int(np.argmax(movement))
    if ball:
        chosen = int(np.argmin(np.linalg.norm(grips[int(ball[0][0])]-ball[0][1:3],axis=1)))
    weight = np.full(len(pose),float(chosen))
    distance = np.linalg.norm(grips[:,0]-grips[:,1],axis=1)/d
    together = np.flatnonzero(distance<.34)
    if not len(together) or together[0]<3:
        return weight
    free = 1-chosen
    k = together[0]
    if close:
        # A player frequently holds the throat in the other hand before
        # bringing the two wrists together. Confirm on multiple exposures.
        areas = []
        for i in range(0,k,2):
            p = grips[i,free]
            scores = _score(fields[i],p,off,d)
            top = np.argmax(scores)
            center = p+off[top,:24].mean(0)*d
            areas.append(scores[top]>.47 and top>=len(off)//2
                         and center[1]<p[1]-.30*d and p[1]<fields[i].shape[0])
        if sum(areas)<max(2,len(areas)*.46):
            return weight
    elif np.median(grips[:k,free,1]-grips[:k,chosen,1])<.70*d:
        return weight
    weight[:k] = float(free)
    weight[k:k+3] = np.linspace(free,chosen,len(weight[k:k+3]))
    return weight


def _path(basis, scores, fps):
    """Viterbi over axial and roll angles, identifying either face of the net."""
    candidates = np.argpartition(scores,-72,axis=1)[:,-72:]
    ids = candidates[0]
    value = scores[0,ids]
    links = []
    for i,next_ids in enumerate(candidates[1:],1):
        a,b = basis[ids],basis[next_ids]
        penalty = .65*(1.-(a[:,0]@b[:,0].T))+.24*(1.-np.abs(a[:,1]@b[:,1].T))
        options = value[:,None]-penalty*(fps/30.)**1.25
        links.append(options.argmax(0))
        value = options.max(0)+scores[i,next_ids]
        ids = next_ids
    j = value.argmax()
    track = [ids[j]]
    for i in reversed(range(len(links))):
        j = links[i][j]
        track.append(candidates[i,j])
    return np.asarray(track[::-1])


def _fit(info, pose, points, d, fps, fields, close, ball, shapes):
    from scipy.ndimage import gaussian_filter1d
    grips = _grips(pose,d)
    basis,offsets = shapes
    weight = _handedness(info,pose,d,ball,close,fields,grips,offsets)
    n = len(pose)
    grip = grips[:,0]*(1.-weight[:,None])+grips[:,1]*weight[:,None]
    elbow = pose[:,2]*(1.-weight[:,None])+pose[:,3]*weight[:,None]
    heading = _unit(grip-elbow)
    center = offsets[:,:24].mean(1)
    scores,raw = [],[]
    axis = basis[:,0]
    for i,field in enumerate(fields):
        h,w = field.shape
        p = grip[i]
        q = _score(field,p,offsets,d)
        raw.append(q)
        location = p+center*d
        direction = heading[i]
        if close:
            # A partially cropped arm supplies only a bearing. Don't snap
            # its racket back onto the face, cap or collar.
            edge = min(p[0],w-p[0],h-p[1])/d
            short = np.arange(len(q))>=len(q)//2
            cost = np.where(short,.09,.0)
            # A thin dark stripe on either edge alone tends to collapse the
            # fitted face. Use the opposite edge when both are observable.
            foreshortening = np.abs(np.cross(basis[:,0],basis[:,1])[:,2])
            cost += .55*np.maximum(0.,.26-foreshortening)
            head = np.linalg.norm(location-points[i,0,:2],axis=1)/d
            cost += .33*np.maximum(0.,1.1-head)
            if edge<.39:
                along = axis[:,:2]@direction
                outward = (np.minimum.reduce([location[:,0],w-location[:,0],h-location[:,1]])<0.)
                cost += .24*(1.-along)-.18*outward
            if weight[i]<.5 and weight[-1]>.5:
                cost += np.where(short,-.16,.1)+.15*(1.+axis[:,1])
            scores.append(q-cost)
        else:
            # A narrow distant rim can vanish against clothes. Prefer the
            # distal continuation of the arm, with room for a relaxed wrist.
            extension = (grip[i]-pose[i,:2].mean(0))/d
            head_dist = np.linalg.norm(location-points[i,0,:2],axis=1)/d
            prior = direction*.55+extension*.48
            if ball and i<=ball[0][0]+2:
                prior = _unit(np.array(ball[0][1:3])-p)+[0.,.56]
            elif ball and p[1]<pose[i,:2].mean(0)[1]-.65*d:
                # The handle continues over the shoulder on a high finish.
                prior = _unit(pose[i,:2].mean(0)-p)*[1.,0.]+[0.,-.36]
            elif direction[1]>.6 and abs(direction[0])<.46:
                prior = .80*extension+direction*.28
            if abs(extension[0])>.45 and extension[1]>.8 and direction[1]>.58:
                prior = np.array([extension[0]*1.4,.46])
            prior = _unit(prior)
            regular = .39*(axis[:,:2]@prior)-.15*np.maximum(0.,.88-head_dist)
            # A raised racket is often nearly edge-on to the observer.
            regular -= .22*np.abs(np.abs(np.cross(basis[:,0],basis[:,1])[:,2])-.48)
            scores.append(q*.53+regular)
    track = _path(basis,np.asarray(scores),fps)
    values = basis[track].copy()
    for i in range(1,n):
        if values[i,1]@values[i-1,1]<0:
            values[i,1] *= -1
    values = gaussian_filter1d(values,max(.7,.055*fps),axis=0,mode='nearest')
    a = _unit(values[:,0])
    b = _unit(values[:,1]-a*np.sum(a*values[:,1],axis=1,keepdims=True))
    strength = np.asarray(raw)[np.arange(n),track]
    if close:
        # With a near-axial view both silhouettes of the rim can collapse
        # onto one dark edge. Preserve the neighbouring face orientation.
        k = np.linalg.norm(a[:,:2],axis=1)
        area = np.cross(a,b)[:,2]
        correction = np.clip((strength-.55)*4.,0.,1.)*np.clip((a[:,2]-.6)*4.,0.,1.)
        angle = np.clip((.24-area)/np.maximum(k,.22),0.,.56)*correction
        angle = gaussian_filter1d(angle,max(.8,fps*.05))
        tangent = np.cross(a,b)
        direction = np.where(b[:,2]>0.,-1.,1.)
        b = _unit(b+angle[:,None]*direction[:,None]*tangent)
        # A horizontally clipped returning blade is witnessed below the
        # wrist by multiple neutral, narrow rim patches at the same edge.
        partial = []
        for i,field in enumerate(fields):
            x,y = grip[i]
            h,w = field.shape
            side = 1. if x<w*.5 else -1.
            inside = x if side>0 else w-x
            if inside<.11*d and y<h-.48*d:
                region = field[int(y+.25*d):int(y+.94*d),::int(side)][:,:max(1,int(.27*d))]
                if np.count_nonzero(region>.29)>.013*d**2:
                    partial.append((i,side))
        if len(partial)>=max(3,.12*fps):
            amount = np.zeros(n)
            for i,side in partial:
                amount[i] = 1.
            amount = gaussian_filter1d(amount,max(.8,.05*fps),mode='nearest')
            sample = np.asarray([-.08*side,.35,.93])
            a = _unit(a*(1.-amount[:,None])+amount[:,None]*sample)
            v = b*(1.-amount[:,None])+np.sign(b[:,:1])*amount[:,None]*[1.,0.,0.]
            b = _unit(v-np.sum(a*v,axis=1,keepdims=True)*a)
    if np.max(strength)<.18 and not ball:
        return
    short = gaussian_filter1d((track>=len(offsets)//2).astype(float),max(1.,.05*fps)) if close else np.zeros(n)
    if close:
        short *= np.where(weight==weight[-1],0.,1.)
    return dict(hand='right' if weight[-1]>.5 else 'left',
                samples=np.column_stack((weight,grip,a,b,short,strength)).round(5).tolist(),
                supported=int(np.count_nonzero(strength>.33)))


def _hue(images, points):
    import cv2
    samples = []
    for i,x,y in points:
        img = images[i]
        radius = max(2,int(img.shape[0]*.018))
        patch = img[max(0,int(y)-radius):int(y)+radius,max(0,int(x)-radius):int(x)+radius]
        if patch.size:
            color = cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
            samples.extend(color[(color[:,:,1]>58)&(color[:,:,2]>45),0])
    if len(samples)<20:
        return
    histogram = np.bincount(samples,minlength=180)
    return int(np.argmax(sum(np.roll(histogram,j) for j in range(-4,5))))


def _mask(image,hue):
    import cv2
    h,s,v = cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    return (np.abs((h.astype(int)-hue+90)%180-90)<13)&(s>44)&(v>47)


def _sleeve(row,points,images,fps):
    """An entering forearm is anchored by the tracked wrist and its garment."""
    from scipy.ndimage import gaussian_filter1d
    h,w = images[0].shape[:2]
    x1,y1,x2,y2 = row['box']
    if (min(x1,w-x2)>.025*w or row['evidence']['face_ratio']>.12
            or row['evidence']['feet_ratio']>.12 or (x2-x1)>.35*w):
        return
    right = (x1+x2)>w
    side = int(right)
    good = np.flatnonzero((points[:,9+side,2]>.4)&(points[:,7+side,2]>.35))
    hue = _hue(images,[(i,*points[i,[7+side,9+side],:2].mean(0)) for i in good])
    if hue is None or len(good)<max(4,fps*.25):
        return
    samples = []
    for i,img in enumerate(images):
        mask = _mask(img,hue)
        y,x = np.nonzero(mask)
        into = (w-x if right else x)
        keep = (into<max(x2-x1,.13*w)*1.3)&(y>y1-.12*h)&(y<y2+.1*h)
        if keep.sum()<.00055*w*h or np.min(into[keep])>.035*w:
            continue
        x,y = x[keep],y[keep]
        near = np.percentile(y,6)
        far = np.percentile(y,97)
        if far-near<.045*h:
            continue
        left_bound = np.median(x[y>=np.percentile(y,82)])
        samples.append([i,left_bound,far,near])
    if len(samples)<len(good)*.50:
        return
    q = np.asarray(samples)
    ticks = np.arange(int(q[0,0]),int(q[-1,0])+1)
    coords = np.column_stack([np.interp(ticks,q[:,0],col) for col in q[:,1:].T])
    coords = gaussian_filter1d(coords,max(1.,fps*.05),axis=0,mode='nearest')
    return dict(segment=row['segment'],actor=row['actor'],side='right' if right else 'left',
                first=int(ticks[0]),samples=coords.round(2).tolist(),hue=hue)



def _occlusion(row, points, lead, images, first, fps):
    """A stationary listener must not inherit a passing player's crossed limbs."""
    from scipy.ndimage import gaussian_filter1d
    scale = row['box'][3]-row['box'][1]
    if row['evidence']['feet_ratio']<.55:
        return
    overlap = np.linalg.norm(points[:,[0,5,6,9,10],:2]-lead[:,[0,5,6,9,10],:2],axis=2)
    duplicate = np.flatnonzero(np.median(overlap,axis=1)<.072*scale)
    if not len(duplicate) or duplicate[0]<fps*.35:
        return
    known = np.flatnonzero((np.arange(len(points))<duplicate[0]) &
                           (np.min(points[:,[0,15,16],2],axis=1)>.48))
    if len(known)<fps*.3:
        return
    feet = np.mean(points[known,15:17,:2],axis=1)
    if np.linalg.norm(np.std(feet,axis=0))>.045*scale:
        return
    center = np.median(feet,axis=0)
    height = float(center[1]-np.median(points[known,0,1]))
    hue = _hue(images,[(i,*points[i,[5,6,11,12],:2].mean(0)) for i in known])
    if hue is None or height<.60*scale:
        return
    start = int(duplicate[0])
    shift = []
    for i in range(start,len(points)):
        y,x = np.nonzero(_mask(images[i],hue))
        keep = (np.abs(x-center[0])<.37*height)&(y>center[1]-.9*height)&(y<center[1]-.46*height)
        if keep.sum()>=.002*height**2:
            shift.append([i,float(np.median(x[keep]))])
    if len(shift)<.4*(len(points)-start):
        return
    t,x = np.asarray(shift).T
    # Do not chase a corrupt pose after overlap. Preserve the planted stance
    # while allowing a small lean toward the witnessed garment.
    reference = int(known[len(known)//2])
    trace = np.interp(np.arange(start,len(points)),t,x)
    trace = gaussian_filter1d(trace, max(1.,fps*.12))
    return dict(actor=row['actor'],segment=row['segment'],first=first+start,
                pose_frame=first+reference,hue=hue,height=round(height,2),
                foot=center.round(2).tolist(),appearance=trace.round(2).tolist(),
                witnesses=len(shift))


def _return(data,shot,images):
    link = (data.get('scene_continuity') or {}).get('registered_returns',{}).get(str(shot['id']))
    if not link or link.get('coverage',0)<.78 or link.get('matches',0)<25:
        return
    owner = next((s for s in data['shots'] if str(s['id'])==str(link['owner'])),None)
    anchor = ((owner or {}).get('racket') or {}).get('occlusion')
    if not anchor or any(str(a['id'])==anchor['actor'] for a in shot['actors']):
        return
    h,w = images[0].shape[:2]
    x,y = anchor['foot']
    a,b,c = np.asarray(link['homography'])@[x/w,y/h,1.]
    if c<.2:
        return
    x,y = a*w/c,b*h/c
    height = anchor['height']
    evidence = []
    for i,img in enumerate(images):
        ys,xs = np.nonzero(_mask(img,anchor['hue']))
        local = np.abs(xs-x)<.34*height
        shirt = local & (ys>y-.9*height)&(ys<y-.43*height)
        foot = local & (np.abs(ys-y)<.10*height)
        if (shirt.sum()>.0018*height**2 and foot.sum()>.0005*height**2 and
                abs(np.median(xs[shirt])-np.median(xs[foot]))<.25*height):
            evidence.append([i,float(np.median(xs[shirt])),float(np.median(xs[foot]))])
    if len(evidence)<max(4,.40*len(images)):
        return
    _,shirt,shoe = np.median(evidence,axis=0)
    return dict(actor=anchor['actor'],owner=str(link['owner']),source_segment=anchor['segment'],
                pose_frame=anchor['pose_frame'],height=height,foot=[round(float(x),2),round(float(y),2)],
                garment=round(float(shirt),2),shoe=round(float(shoe),2),matches=len(evidence),
                reason='registered_view_garment_and_shoe')


def _rear_swing(anchor,images,ref,pose,scale,fps):
    """Test for a low prop behind a high, gesturing hand on a return view."""
    from scipy.ndimage import gaussian_filter1d
    import cv2
    x,y = anchor['foot']
    span = anchor['height']
    if np.median(pose[:,1,0]-pose[:,0,0])<.06*span/scale:
        return
    baseline = y-.49*span
    x0,y0 = max(0,int(x-.58*span)),max(0,int(baseline-.14*span))
    x1,y1 = int(x+.58*span),int(baseline+.4*span)
    groups = []
    for i,img in enumerate(images):
        part = img[y0:y1,x0:x1]
        if not part.size:
            return
        delta = cv2.absdiff(cv2.cvtColor(part,cv2.COLOR_BGR2GRAY),ref[y0:y1,x0:x1])
        py,px = np.nonzero((delta>22)&(np.ptp(part,axis=2)<47))
        px,py = px+x0,py+y0
        keep = (np.abs(px-x)>.24*span)&(py>baseline-.08*span)
        if keep.sum()>.006*span**2:
            groups.append([i,np.median(px[keep]),np.median(py[keep])])
    if (len(groups)<fps*.24 or np.min(pose[:,5,1])*scale>baseline-.27*span
            or np.ptp(np.asarray(groups)[:,2])<.13*span):
        return
    # Where the arc disappears into the occluder keep the head down. No
    # evidence supports a second racket projecting out of the raised hand.
    path = np.tile([0.,1.],(len(images),1))
    for i,cx,cy in groups:
        path[i] = _unit(np.asarray([cx-x,cy-baseline]))
    axis = _unit(gaussian_filter1d(path,max(1.,fps*.067),axis=0,mode='nearest'))
    hand = 'right'
    values = np.zeros((len(images),11))
    values[:,0] = 1.
    values[:,1:3] = [x/scale,baseline/scale]
    values[:,3:5] = axis
    values[:,6:8] = np.stack([-axis[:,1],axis[:,0]],axis=1)*.53
    values[:,8] = np.sqrt(1.-.53**2)
    return dict(actor=anchor['actor'],hand=hand,samples=values.round(5).tolist(),
                supported=len(groups),reason='low_rim_on_registered_return')


def prepare(data,shot,info,cancel):
    """Only fresh stock casts with corroborated racket semantics are eligible."""
    if (not info or not _tennis(info) or shot.get('held_props') or
            data.get('held_prop_mode','AUTO')!='AUTO' or data.get('people_focus','ALL')!='ALL' or
            any(data.get('cast_signature') or ())):
        return False
    # A repeated worker pass must not leave an old rejected proposal in
    # the task router, which chooses the first nonempty shot record.
    shot.pop('racket',None)
    rows = (shot.get('stage_roles') or {}).get('actors') or []
    row = next((r for r in rows if r['role']=='principal'),None)
    n = shot['end']-shot['first']
    fps = float(data['fps'])
    if not row or len(rows)>2 or n<max(4,.25*fps) or row['evidence']['duration_ratio']<.88:
        return False
    points = _poses(shot,row,n)
    if points is None:
        return False
    pose = _motion(points,fps)
    if pose is None or np.mean(points[:,9:11,2]>.43)<.54:
        return False
    import cv2
    if __package__:
        from .previs_prop_observation import _images
    else:
        from previs_prop_observation import _images
    d = _diameter(row,pose)
    w,h = data['width'],data['height']
    if not .055*h<d<.92*h:
        return False
    # Work at bounded resolution. Projection and stored tracks use source units.
    scale = min(1.,540./max(h,w))
    dims = round(w*scale),round(h*scale)
    images = [cv2.resize(im,dims,interpolation=cv2.INTER_AREA) if scale!=1. else im
              for _,im in _images(data,shot['first'],set(range(n)),cancel)]
    if len(images)!=n:
        return False
    ref = np.median([cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images[::max(1,n//10)]],
                    axis=0).astype(np.uint8)
    close = row['evidence']['feet_ratio']<.35 and d>.22*h
    fields = []
    blobs = []
    for i,img in enumerate(images):
        if i%8==0:
            cancel()
        fields.append(_response(img,d*scale,None if close else ref))
        blobs.append(_yellow(img,d*scale))
    ball = _flight(blobs,_grips(pose,d)*scale,d*scale,fps)
    shapes = _templates(close)
    def fit(actor,xy,pts,diam,flight):
        scaled = pts.copy()
        scaled[:,:,:2] *= scale
        track = _fit(info,xy*scale,scaled,diam*scale,fps,fields,close,flight,shapes)
        if track:
            samples = np.asarray(track['samples'])
            samples[:,1:3] /= scale
            track.update(actor=actor['actor'],segment=actor['segment'],samples=samples.round(5).tolist(),
                         arms=xy[:,2:6].round(2).tolist(),diameter=round(float(diam),3))
        return track
    track = fit(row,pose,points,d,ball)
    if not track or (not ball and track['supported'] < max(3,.06*n)):
        return False
    if not _physical_support(track,images,fields,scale,close,ball,fps,cancel):
        return False
    first = shot['first']+1
    samples = np.asarray(track['samples'])
    hands = np.flatnonzero(np.diff(samples[:,0]>=.5))+1
    selected = {0,n-1,*hands,int(np.argmax(samples[:,-1])),int(np.argmax(samples[:,4])),
                int(np.argmin(samples[:,4])),int(np.argmax(samples[:,3]))}
    if ball:
        selected.update([int(ball[0][0]),int(ball[-1][0]),int(min(ball,key=lambda p:p[2])[0])])
        ball = [[int(i)+first,round(x/scale,2),round(y/scale,2),round(r/scale,2)] for i,x,y,r in ball]
    state = dict(actor=row['actor'],side=track['hand'],tracks=[track],ball=ball,close=bool(close),
                 evidence=dict(semantic='tennis_racket',rim_samples=track['supported'],ball_samples=len(ball)),
                 anchors=info.get('frames',[]),handoffs=[first+int(v) for v in hands])
    if len(rows)==1 and not close:
        state['return'] = _return(data,shot,images)
        if state['return']:
            rear = _rear_swing(state['return'],images,ref,pose,scale,fps)
            if rear:
                state.update(rear=rear,actor=rear['actor'],side=rear['hand'],handoffs=[])
                state['evidence']['rear_samples'] = rear['supported']
    for peer in rows:
        if peer==row:
            continue
        joint = _poses(shot,peer,n)
        if joint is None:
            continue
        if close and peer['evidence']['face_ratio']<.12:
            small = joint.copy()
            small[:,:,:2] *= scale
            sleeve = _sleeve(dict(peer,box=[v*scale for v in peer['box']]),small,images,fps)
            if sleeve:
                sleeve['samples'] = (np.asarray(sleeve['samples'])/scale).round(2).tolist()
                selected.add(sleeve['first'])
                sleeve['first'] += first
                state['sleeve'] = sleeve
        if not close:
            small = joint.copy()
            small[:,:,:2] *= scale
            ref_points = points.copy()
            ref_points[:,:,:2] *= scale
            hold = _occlusion(dict(peer,box=[v*scale for v in peer['box']]),small,ref_points,images,first,fps)
            if hold:
                hold['scale'] = scale
                state['occlusion'] = hold
                selected.add(hold['first']-first)
            elif peer['evidence']['feet_ratio']>.78 and peer['evidence']['duration_ratio']>.88:
                other = _motion(joint,fps)
                if other is not None:
                    diameter = _diameter(peer,other)
                    if np.max(np.linalg.norm(np.ptp(other[:,4:6],axis=0),axis=1))>.42*diameter:
                        partner = fit(peer,other,joint,diameter,[])
                        if (partner and partner['supported']>.12*n and
                                sum(_tennis(dict(subjects=[s])) for s in info.get('subjects',()))>=2):
                            state['tracks'].append(partner)
    state['review_frames'] = sorted(first+int(v) for v in selected)
    state['scale'] = scale
    shot['racket'] = state
    return True


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_racket_scene
    return previs_racket_scene.install(scene,shot,actors,cam,w,h,fps)

