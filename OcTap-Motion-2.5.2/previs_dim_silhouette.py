"""Measure underexposed performers whose clothing and face have almost no chroma."""
import cv2
import numpy as np

_LIFT = np.uint8(255 * (np.arange(256) / 255.) ** .42)


def _aligned(now, old):
    pts = cv2.goodFeaturesToTrack(old, 180, .009, 6)
    if pts is None or len(pts) < 8:
        return None
    xy, status, _ = cv2.calcOpticalFlowPyrLK(old, now, pts, None)
    if xy is None:
        return None
    good = status.ravel() > 0
    if good.sum() < 8:
        return None
    mat, keep = cv2.estimateAffinePartial2D(pts[good], xy[good], ransacReprojThreshold=2.2)
    if mat is None or keep is None or keep.mean() < .45:
        return None
    return cv2.warpAffine(old, mat, now.shape[::-1], borderMode=cv2.BORDER_REPLICATE)


def _foreground(gray, neighbors):
    aligned = [a for old in neighbors if (a := _aligned(gray, old)) is not None]
    if len(aligned) < 2:
        return None
    difference = np.abs(gray - np.median(aligned, axis=0)).astype('uint8')
    difference = cv2.GaussianBlur(difference, (5, 5), 0)
    difference[gray > 203] = 0
    mask = np.uint8(difference > 11)
    h, w = mask.shape
    size = max(5, round(.05*h) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    choices = []
    for k, (x, y, bw, bh, area) in enumerate(stats[1:], 1):
        if (area < .007*w*h or area > .40*w*h or min(bw, bh) < .15*h or
                y > .77*h or not .29 < bw/bh < 2.9):
            continue
        yy, xx = np.nonzero((labels == k) & (difference >= 13))
        if len(xx) < .003*w*h:
            continue
        # Use robust extents; wisps from the shadow or an overlay must not set head height.
        lo = np.percentile(yy, 5)
        hi = np.percentile(yy, 89)
        if hi-lo < .13*h:
            continue
        top = yy <= lo + .11*(hi-lo)
        middle = (yy > lo+.36*(hi-lo)) & (yy < lo+.69*(hi-lo))
        if not top.any() or not middle.any():
            continue
        head = np.array([np.median(xx[top]), np.median(yy[top])])
        # Favor the connected foreground directly below the head. A reaching
        # arm or a second silhouette beside it can otherwise determine torso roll.
        near_axis = middle & (np.abs(xx-head[0]) < 1.15*np.abs(yy-head[1])+.10*(hi-lo))
        if near_axis.sum() >= .12*middle.sum():
            middle = near_axis
        hip = np.array([np.median(xx[middle]), np.median(yy[middle])])
        choices.append(dict(box=[x, y, bw, bh], area=int(area), head=head,
                            hip=hip, height=hi-lo))
    return max(choices, key=lambda row:row['area']) if choices else None


def _corroborate(image, row, detector, pose):
    h, w = image.shape[:2]
    x, y, bw, bh = row['box']
    origin = (x + .5*bw, y + .5*bh)
    body = row['hip'] - row['head']
    tilt = np.degrees(np.arctan2(body[0], body[1]))
    side = max(bw, bh, .44*h)
    best_pose = None
    votes = []
    rois, matrices = [], []
    for angle in (0., -np.clip(abs(tilt), 25, 65), np.clip(abs(tilt), 25, 65)):
        mat = cv2.getRotationMatrix2D(origin, float(angle), 256/side)
        mat[:, 2] += [160-origin[0], 160-origin[1]]
        rois.append(cv2.warpAffine(image, mat, (320, 320)))
        matrices.append(mat)
    # A bent or partly hidden body is often recognizable only in its original
    # scene context. Preserve context and try both diagonal orientations.
    for angle in (-35., 35., -90., 90.):
        center = (w/2, h/2)
        mat = cv2.getRotationMatrix2D(center, angle, 1.)
        rw = round(abs(mat[0,0])*w + abs(mat[0,1])*h)
        rh = round(abs(mat[0,1])*w + abs(mat[0,0])*h)
        mat[:,2] += [rw/2-center[0], rh/2-center[1]]
        whole = cv2.warpAffine(image, mat, (rw,rh))
        # A source-centred tile preserves long horizontal limbs. This tile is
        # for detector confirmation; it never sets the actor's world transform.
        left = max(0, int(origin[0]-.72*h))
        right = min(w, int(origin[0]+.95*h))
        tiles = [(left,0,right,h)]
        if w > 1.7*h:
            tile_w, tile_h = round(1.12*h), round(.65*h)
            for left0 in np.linspace(0,w-tile_w,3,dtype=int):
                if left0 <= origin[0] <= left0+tile_w:
                    top=(h-tile_h)//2
                    tiles.append((left0,top,left0+tile_w,top+tile_h))
        for x0,y0,x1,y1 in tiles:
            poly = cv2.transform(np.array([[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]],np.float32),mat)[0]
            xx,yy,ww,hh = cv2.boundingRect(poly)
            X,Y=min(rw,xx+ww),min(rh,yy+hh)
            xx,yy=max(0,xx),max(0,yy)
            rois.append(whole[yy:Y, xx:X])
            shifted=mat.copy();shifted[:,2]-=[xx,yy];matrices.append(shifted)
    model, device = detector()
    for roi, mat in zip(rois, matrices):
        result = model.predict(roi, classes=[0], conf=.18, imgsz=640,
                               device=device, half=device==0, verbose=False)[0]
        for box, prob in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().tolist()):
            a, b, A, B = box
            if B-b < .075*roi.shape[0] or A-a < .022*roi.shape[1]:
                continue
            inv = cv2.invertAffineTransform(mat)
            center = cv2.transform(np.array([[[(a+A)/2, (b+B)/2]]], np.float32), inv)[0, 0]
            if not (x <= center[0] <= x+bw and y <= center[1] <= y+bh):
                continue
            votes.append(prob)
            kp, sc = pose(roi, bboxes=[box, box+[-3,-3,3,3]])
            score = sc.min(axis=0)*(np.linalg.norm(kp[0]-kp[1], axis=1)<13)
            points = cv2.transform(kp.mean(axis=0)[None], inv)[0]
            score *= ((points[:,0] >= 0) & (points[:,0] < w) &
                      (points[:,1] >= 0) & (points[:,1] < h))
            quality = score[[5,6,11,12]].mean() + .025*(score[5:]> .36).sum()
            if best_pose is None or quality > best_pose[0]:
                best_pose = quality, np.c_[points, score]
    return max(votes, default=0.), best_pose


def observe(cap, start, end, first, fps, detector, pose, cancel):
    """Return a shot-local head path only with motion and repeated person detections."""
    if end-start < max(8, round(.35*fps)):
        return None
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    scale = min(1., 720/max(size))
    canvas = tuple(max(1,round(v*scale)) for v in size)
    cache = {}
    def read(f):
        if f not in cache:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first+f)
            ok, im = cap.read()
            if not ok:
                raise ValueError('暗光人物视频解码不完整')
            scaled = cv2.resize(im, canvas, interpolation=cv2.INTER_AREA) if scale < 1 else im
            cache[f] = cv2.LUT(scaled, _LIFT)
        return cache[f]
    stride = max(2, round(fps*.16))
    radius = max(4, round(.46*fps))
    rows = []
    for f in sorted(set(range(start, end, stride)) | {end-1}):
        cancel()
        times = sorted(set(max(start,min(end-1,f+d)) for d in (-radius, -radius//2, radius//2, radius))-{f})
        im = read(f)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        row = _foreground(gray, [cv2.cvtColor(read(t), cv2.COLOR_BGR2GRAY) for t in times])
        for t in list(cache):
            if t < f-radius:
                del cache[t]
        if row is None:
            continue
        prob, measurement = _corroborate(im, row, detector, pose)
        rows.append((f, row, prob, measurement))
    if len(rows) < 3:
        return None
    votes = [f for f, _, prob, _ in rows if prob >= .25]
    if len(votes) < 2 or votes[-1]-votes[0] < stride or max(r[2] for r in rows) < .38:
        return None
    med_height = np.median([r['height'] for _,r,_,_ in rows])
    # Choose the best continuous moving component; an unrelated actor/prop entering
    # near a cut cannot drag the same skeleton across the picture.
    paths = []
    for f, row, prob, measurement in rows:
        head = row['head']
        if measurement is not None and measurement[0] > .32 and row['height'] > .58*canvas[1]:
            kp = measurement[1]
            seen = kp[:5,2] > .34
            if seen.sum() >= 2:
                model_head = np.median(kp[:5,:2][seen], axis=0)
                if np.linalg.norm(head-model_head) < .66*med_height:
                    head = model_head
        step = (f, head, row, prob, measurement)
        match = [(np.linalg.norm(path[-1][1]-head), idx) for idx,path in enumerate(paths)
                 if f-path[-1][0] <= stride*3 and np.linalg.norm(path[-1][1]-head) < .80*med_height]
        if match:
            paths[min(match)[1]].append(step)
        else:
            paths.append([step])
    path = max(paths, key=lambda p:len(p)+sum(x[3] for x in p))
    if (len(path)<3 or sum(x[3]>=.25 for x in path)<2 or
            path[-1][0]-path[0][0] < max(.26*fps,.55*(end-start-1))):
        return None
    from scipy.ndimage import median_filter, gaussian_filter1d
    frames = np.array([v[0] for v in path])
    xy = np.asarray([v[1] for v in path])/scale
    span = np.median([v[2]['height'] for v in path])/scale
    if np.linalg.norm(np.ptp(xy,axis=0)) < .08*span:
        return None
    smooth = median_filter(xy, size=(3,1), mode='nearest')
    head = .65*smooth+.35*xy
    ix = np.arange(frames[0],frames[-1]+1)
    width = max(6., .19*span)
    head = gaussian_filter1d(np.column_stack([np.interp(ix,frames,head[:,i]) for i in (0,1)]),
                             max(.8,.045*fps),axis=0,mode='nearest')
    track = [(int(f),np.r_[p,width]) for f,p in zip(ix,head)]
    angles, samples = [], []
    for f,p,r,_,measured in path:
        axis = (r['hip']-p)/scale
        angles.append((f, np.arctan2(axis[0],max(.08*span,axis[1]))))
        if measured is not None and measured[0] > .33:
            kp=measured[1].copy();kp[:,:2]/=scale
            face=kp[:5,2]>.3
            if face.any() and np.linalg.norm(np.median(kp[:5,:2][face],axis=0)-p/scale) < width*1.6:
                samples.append((f,kp))
    return track, samples, angles

def _crossing(images, start, end, radius):
    """Follow a fast blurred subject only when independent flow spans both anchors."""
    delta=end-start
    distance=np.linalg.norm(delta)
    direction=delta/max(1.,distance)
    yy,xx=np.ogrid[:images[0].shape[0],:images[0].shape[1]]
    along=(xx-start[0])*direction[0]+(yy-start[1])*direction[1]
    across=np.abs((xx-start[0])*direction[1]-(yy-start[1])*direction[0])
    sections=(np.array([.16,.5,.84])*distance)[:,None,None]
    bands=(np.abs(along-sections)<max(.21*distance,radius)) & (across<1.1*radius)
    evidence=[]
    for old,now in zip(images,images[1:]):
        registered=_aligned(now,old)
        if registered is None:
            evidence.append(np.zeros(3))
            continue
        flow=cv2.calcOpticalFlowFarneback(registered,now,None,.5,3,19,3,5,1.2,0)
        forward=flow@direction
        diff=cv2.absdiff(registered,now)>6
        strengths=[]
        for band in bands:
            active=band & diff
            if active.sum() < max(8,.035*band.sum()):
                strengths.append(0.)
            else:
                strengths.append(max(0.,np.percentile(forward[active],70)))
        evidence.append(strengths)
    evidence=np.asarray(evidence)
    # Each section must independently show the same direction of travel. A cut,
    # two static heads or a camera pan cannot justify filling the intervening gap.
    if np.any((evidence>max(.8,.035*radius)).sum(axis=0)<2):
        return None
    times=np.arange(len(evidence))
    weighted=(evidence.T@times)/np.maximum(1.e-6,evidence.sum(axis=0))
    if weighted[-1] < weighted[0]-max(2.,.12*len(times)):
        return None
    activity=np.percentile(evidence,70,axis=1)
    progress=np.r_[0.,np.cumsum(activity)]
    if progress[-1]<.18*distance:
        return None
    return progress/progress[-1]


def join(cap, path, following, first, fps):
    """Use a confirmed later head as a backwards optical anchor within one shot."""
    start = path[0][0]
    last, anchor = following[0]
    if last-path[-1][0] != 1:
        return False
    if np.linalg.norm(anchor[:2]-path[-1][1][:2]) > max(2.,path[-1][1][2])*7:
        return False
    # Only the short interval approaching the handover can inherit the anchor.
    begin = max(start,last-round(.55*fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES,first+begin)
    images = []
    scale = min(1.,720/cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    for _ in range(begin,last+1):
        ok, im = cap.read()
        if not ok:
            return False
        if scale<1:
            im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        images.append(cv2.LUT(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),_LIFT))
    xy=anchor[:2].copy()*scale
    radius=max(8.,anchor[2]*scale)
    backward={last:xy.copy()/scale}
    for f in range(last,begin,-1):
        now,previous=images[f-begin],images[f-begin-1]
        mask=np.zeros_like(now)
        cv2.circle(mask,tuple(np.rint(xy).astype(int)),round(radius),255,-1)
        pts=cv2.goodFeaturesToTrack(now,40,.012,3,mask=mask)
        if pts is None or len(pts)<3:
            break
        then,ok,_=cv2.calcOpticalFlowPyrLK(now,previous,pts,None)
        check,back,_=cv2.calcOpticalFlowPyrLK(previous,now,then,None)
        good=(ok.ravel()>0)&(back.ravel()>0)&(np.linalg.norm(check[:,0]-pts[:,0],axis=1)<2.)
        if good.sum()<3:
            break
        xy+=np.median((then-pts)[good,0],axis=0)
        backward[f-1]=xy.copy()/scale
    overlap=[np.linalg.norm(p[:2]-backward[f]) for f,p in path if f in backward]
    near=np.linalg.norm(anchor[:2]-path[-1][1][:2])<=.65*max(path[-1][1][2],anchor[2])
    traced=(len(overlap)>=max(3,round(.15*fps)) and min(overlap)<1.1*radius/scale)
    crossing=None
    if not near and not traced:
        origin=next((p[:2] for f,p in path if f>=begin),path[0][1][:2])
        crossing=_crossing(images,origin*scale,anchor[:2]*scale,max(radius,.7*path[0][1][2]*scale))
        if crossing is None:
            return False
    for f,p in path:
        if f<begin:
            continue
        u=(f-begin)/max(last-begin,1)
        weight=u*u*(3.-2.*u)
        if crossing is not None:
            u=float(crossing[f-begin])
            p[:2]=(1-u)*p[:2]+u*anchor[:2]
            p[2]=(1-u)*p[2]+u*anchor[2]
            continue
        target=backward.get(f)
        if target is None:
            earliest=min(backward)
            weight*=min(1.,max(0.,1.-(earliest-f)/max(1,.23*fps)))
            target=backward[earliest]
        p[:2]=(1-weight)*p[:2]+weight*target
        p[2]=(1-weight)*p[2]+weight*anchor[2]
    return True

def contact_observations(cap, track, first, fps):
    """Two separated, persistent contact patches alongside an established upper body."""
    runs, active = [], []
    for f, p in track:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first+f)
        ok, image = cap.read()
        if not ok:
            raise ValueError('暗光人物视频解码不完整')
        x,y,r = p
        h,w = image.shape[:2]
        lo=np.maximum(0,np.floor([x-3.1*r,y-.55*r]).astype(int))
        hi=np.minimum([w,h],np.ceil([x+3.1*r,y+3.3*r]).astype(int))
        if np.any(hi-lo<5):
            if active: runs.append(active)
            active=[]
            continue
        cropped=image[lo[1]:hi[1],lo[0]:hi[0]]
        b,g,red=cv2.split(cv2.LUT(cropped,_LIFT).astype(np.int16))
        warm=np.uint8((red-g>3)&(red-b>1)&(red>48))
        warm=cv2.morphologyEx(warm,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        _,_,stats,centers=cv2.connectedComponentsWithStats(warm)
        choices=[[],[]]
        for stat, point in zip(stats[1:],centers[1:]):
            area=stat[4]
            dx,dy=(point+lo-p[:2])/r
            if (.06*r*r < area < .84*r*r and .62<abs(dx)<2.95 and -.30<dy<3.0
                    and .30<stat[2]/max(1,stat[3])<3.3):
                choices[int(dx>0)].append((area,point+lo))
        pair=np.array([max(items,key=lambda z:z[0])[1] for items in choices if items])
        if len(pair)==2 and active and (f!=active[-1][0]+1 or
                np.max(np.linalg.norm(pair-active[-1][1],axis=1))>.55*r):
            runs.append(active)
            active=[]
        if len(pair)==2:
            active.append((f,pair,r))
        else:
            if active:runs.append(active)
            active=[]
    if active:runs.append(active)
    return [run for run in runs if len(run)>=max(3,round(.12*fps)) and
            np.max(np.ptp(np.array([pair for _,pair,_ in run]),axis=0))<np.median([r for _,_,r in run])*.65]


def fit_contacts(rotations, roots, rest, ix, cameras, intrinsics, runs, fps):
    """Keep limb lengths; only verified support wrists may steer the elbow chain."""
    if not runs:
        return rotations
    try:
        from .previs_deck_contact import _positions, _rotate
        from .anthro_arms import _ray_offsets
    except ImportError:
        from previs_deck_contact import _positions, _rotate
        from anthro_arms import _ray_offsets
    joints=_positions(rotations,roots,rest)
    out=rotations.copy()
    for run in runs:
        times=np.array([f for f,_,_ in run])
        pairs=np.array([p for _,p,_ in run])
        fade=max(2,round(.16*fps))
        for i in np.flatnonzero((ix>=times[0]-fade)&(ix<=times[-1]+fade)):
            f=ix[i]
            dist=max(0,times[0]-f,f-times[-1])
            weight=max(0.,1-dist/fade)
            if weight==0:continue
            j=int(np.clip(np.searchsorted(times,f),0,len(times)-1))
            targets=.65*np.median(pairs,axis=0)+.35*pairs[j]
            # The labels follow the projected shoulders of this actual rig.
            local=(joints[i,[16,17]]-cameras[i,:3,3])@cameras[i,:3,:3]
            sides=np.argsort(local[:,0]/np.maximum(.01,-local[:,2]))
            for side, target in zip(sides,targets):
                sh,el,wr=joints[i,[16+side,18+side,20+side]]
                upper,lower=el-sh,wr-el
                offset=_ray_offsets(wr[None],target[None],cameras[i:i+1],intrinsics[i:i+1])[0]
                reach=np.linalg.norm(upper)+np.linalg.norm(lower)
                if np.linalg.norm(offset)>1.85*reach:continue
                direction=wr+weight*offset-sh
                length=np.linalg.norm(direction)
                if length<.01:continue
                ray=direction/length
                la,lb=np.linalg.norm(upper),np.linalg.norm(lower)
                length=np.clip(length,abs(la-lb)+.001,reach-.001)
                pole=upper-ray*np.dot(ray,upper)
                if np.linalg.norm(pole)<.05*la:
                    pole=cameras[i,:3,2]-ray*np.dot(ray,cameras[i,:3,2])
                along=(la*la-lb*lb+length*length)/(2*length)
                bend=ray*along+pole/max(1e-6,np.linalg.norm(pole))*np.sqrt(max(0.,la*la-along*along))
                up=_rotate(upper,bend,np.pi)
                down=_rotate(lower,ray*length-bend,np.pi)
                out[i,16+side]=up@rotations[i,16+side]
                for bone in (18+side,20+side,22+side):
                    out[i,bone]=down@rotations[i,bone]
    return out
