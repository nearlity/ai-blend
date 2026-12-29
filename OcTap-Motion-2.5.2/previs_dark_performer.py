"""Recover visible motion in underexposed shots when full-body tracking has a gap."""
from pathlib import Path
import hashlib
import zipfile

import cv2
import numpy as np


_LIFT = np.uint8(255 * (np.arange(256) / 255.)**.42)


def _patches(image):
    """Warm moving patches propose locations; they never establish a person."""
    h, w = image.shape[:2]
    b, g, r = cv2.split(image.astype(np.int16))
    mask = ((r > 48) & (r < 241) & (r - g > 9) & (r - b > 1)).astype('uint8')
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    patches = []
    for j in np.argsort(-stats[1:, -1]) + 1:
        x, y, bw, bh, area = stats[j]
        if (.00032*w*h < area < .055*w*h and min(bw, bh) > .025*h
                and .40 < bw/bh < 2.8 and area/(bw*bh) > .38 and centers[j, 1] < .94*h):
            patches.append(np.r_[centers[j], np.sqrt(area)])
    return patches[:6]


def _assign(tracks, patches, f, fps):
    pairs = []
    for i, track in enumerate(tracks):
        prev, p = track[-1]
        gap = f-prev
        if gap > max(2, round(.19*fps)):
            continue
        for j, q in enumerate(patches):
            radius = max(p[2], q[2])
            distance = np.linalg.norm(q[:2]-p[:2])/radius
            ratio = abs(np.log(p[2]/q[2]))
            cost = distance
            if len(track) > 1:
                old, last = track[-2]
                velocity = (p[:2]-last[:2])/(prev-old)
                forecast = p[:2]+np.clip(velocity*gap,-radius,radius)
                cost = .55*distance+.45*np.linalg.norm(q[:2]-forecast)/radius
            if distance < 1.32*gap**.65 and ratio < .85:
                pairs.append((cost+.70*ratio+.12*(gap-1), i, j))
    used, matched = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used and j not in matched:
            tracks[i].append((f, patches[j]))
            used.add(i)
            matched.add(j)
    tracks.extend([[(f, p)] for j, p in enumerate(patches) if j not in matched])


def _track_patches(cap, free, fps, cancel, first=0, cuts=()):
    groups, tracks = [], []
    previous = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    for f, available in enumerate(free):
        cancel()
        if not cap.grab():
            break
        if f in cuts:
            groups.extend(tracks)
            previous,tracks = None,[]
        if not available:
            if tracks:
                groups.extend(tracks)
                tracks = []
            previous = None
            continue
        ok, frame = cap.retrieve()
        if not ok:
            raise ValueError('暗光人物检查视频解码不完整')
        small = cv2.resize(frame, (80, 48), interpolation=cv2.INTER_AREA)
        median, upper = np.percentile(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), [50, 90])
        if median > 32 or upper > 84:
            groups.extend(tracks)
            tracks, previous = [], None
            continue
        tiny = cv2.LUT(small, _LIFT)[4:-4, 5:-5]
        if previous is not None and cv2.absdiff(tiny, previous).mean() > 18:
            groups.extend(tracks)
            tracks = []
        previous = tiny
        stale = [t for t in tracks if f-t[-1][0]>max(2,round(.19*fps))]
        if stale:
            groups.extend(stale)
            tracks = [t for t in tracks if f-t[-1][0]<=max(2,round(.19*fps))]
        _assign(tracks, _patches(cv2.LUT(frame, _LIFT)), f, fps)
    groups.extend(tracks)
    valid = []
    for track in groups:
        if len(track) < max(5, round(.29*fps)):
            continue
        patch = np.asarray([p for _, p in track])
        span = np.linalg.norm(np.ptp(patch[:, :2], axis=0))
        if span < max(9, np.median(patch[:, 2])*.55):
            continue
        valid.append(track)
    return valid


def _matching_boxes(track, history, fps):
    """A terminated detector track may corroborate the last visible patch."""
    evidence = []
    for f, p in track:
        t = round(f*30/fps)
        for k in range(max(0,t-1), min(len(history), t+4)):
            for row in history[k]:
                x,y,X,Y = row['box']
                if (row.get('confidence',0) >= .30 and x < p[0] < X and y-.15*p[2] < p[1] < y+.46*(Y-y)
                        and 1.4*p[2] < X-x < 11*p[2] and 2*p[2] < Y-y < 14*p[2]):
                    evidence.append((k, row['confidence'], [X-x,Y-y,.5*(x+X)-p[0]]))
    return evidence


def _detected(track, history, fps):
    rows = _matching_boxes(track,history,fps)
    return bool(len({k for k,_,_ in rows})>=2 and max(v for _,v,_ in rows)>=.50)


def _independent_motion(cap, track, first):
    """Reject colored lettering, seats or props carried along by a camera pan."""
    indices = np.unique(np.linspace(0,len(track)-1,min(len(track),7),dtype=int))
    previous = None
    displacement = [np.zeros(2)]
    for idx in indices:
        f,p = track[idx]
        cap.set(cv2.CAP_PROP_POS_FRAMES,first+f)
        ok, frame = cap.read()
        if not ok:
            return False
        gray = cv2.cvtColor(cv2.LUT(frame,_LIFT),cv2.COLOR_BGR2GRAY)
        if previous is not None:
            old,q = previous
            mask = np.full_like(old,255)
            cv2.circle(mask,tuple(q[:2].round().astype(int)),round(2*q[2]),0,-1)
            corners = cv2.goodFeaturesToTrack(old,140,.012,max(4,gray.shape[0]//36),mask=mask)
            if corners is not None and len(corners)>=8:
                found,status,_ = cv2.calcOpticalFlowPyrLK(old,gray,corners,None,winSize=(19,19),maxLevel=3)
                good = status.ravel()>0
                if good.sum()>=8:
                    mat,keep = cv2.estimateAffinePartial2D(corners[good],found[good],ransacReprojThreshold=2.6)
                    if mat is not None and keep.sum()>=max(6,good.sum()*.40):
                        displacement.append(displacement[-1]+p[:2]-mat@np.r_[q[:2],1.])
        previous = gray,p
    if len(displacement)<3:
        return False
    return np.linalg.norm(np.ptp(displacement,axis=0)) > max(5.,.32*np.median([p[2] for _,p in track]))


def _body(image, patch, pose):
    """Probe upside-down/sideways bodies. Confirm limbs across two independent crops."""
    xy, radius = patch[:2], max(11., patch[2]*1.22)
    best = None
    for angle in range(0, 360, 45):
        mat = cv2.getRotationMatrix2D(tuple(xy), angle, 32./radius)
        mat[:,2] += [96-xy[0], 43-xy[1]]
        roi = cv2.warpAffine(image, mat, (192,256))
        points, scores = pose(roi, bboxes=[[16,12,176,252], [0,0,192,256]])
        stable = np.min(scores,axis=0)*(np.linalg.norm(points[1]-points[0],axis=1) < 13)
        mean = points.mean(axis=0)
        source = cv2.transform(mean[None], cv2.invertAffineTransform(mat))[0]
        h,w = image.shape[:2]
        stable *= (source[:,0] >= 1) & (source[:,0] < w-1) & (source[:,1] >= 1) & (source[:,1] < h-1)
        head_offset = np.linalg.norm(mean[:5]-[96,43],axis=1)
        error = np.median(head_offset[np.argsort(-stable[:5])[:3]])
        torso = stable[[5,6,11,12]].mean()
        limbs = int(np.sum(stable[5:] > .35))
        score = torso+.042*limbs-.0035*min(error,65)
        if best is None or score > best[0]:
            best = score, limbs, torso, error, np.c_[source, stable]
    return best


def _observe(cap, track, pose, history, fps, cancel, first=0):
    detector = _detected(track,history,fps)
    samples = []
    stride = max(1, round(fps/20))
    for f, patch in track[::stride]:
        cancel()
        cap.set(cv2.CAP_PROP_POS_FRAMES, first+f)
        ok, frame = cap.read()
        if not ok:
            raise ValueError('暗光姿态检查视频解码不完整')
        image = cv2.LUT(frame, _LIFT)
        measurement = _body(image,patch,pose)
        if measurement[1] < 3 and measurement[2] >= .20:
            # A clipped face or turned back can occupy much less of its visible
            # patch than a frontal face. Query the surrounding torso as well.
            wide = patch.copy()
            wide[2] *= 1.40
            alternate = _body(image,wide,pose)
            if alternate[0] > measurement[0]:
                measurement = alternate
        _, limbs, torso, error, kp = measurement
        if limbs >= 3 and torso > .30 and error < 24:
            samples.append((f,kp))
    if not detector and (len(samples) < 2 or samples[-1][0]-samples[0][0] < .07*fps):
        return None
    # Only propagate while the same measured patch stays in the picture.
    return samples, detector


def _region_boxes(frame, center, widths, detector):
    h,w = frame.shape[:2]
    crops,offsets = [],[]
    for width in widths:
        x,y = np.maximum(0,np.floor(center-[width,.58*width]).astype(int))
        X,Y = np.minimum([w,h],np.ceil(center+[width,1.35*width]).astype(int))
        if min(X-x,Y-y)<24:
            continue
        region = frame[y:Y,x:X]
        for image in (region,cv2.LUT(region,_LIFT),cv2.convertScaleAbs(region,alpha=5.)):
            crops.append(image)
            offsets.append(np.array([x,y,x,y]))
    boxes = []
    if crops:
        model,device = detector()
        results = model.predict(crops,classes=[0],conf=.24,imgsz=480,device=device,
                                half=device==0,verbose=False)
        for row,offset in zip(results,offsets):
            for b,value in zip(row.boxes.xyxy.cpu().numpy(),row.boxes.conf.cpu().tolist()):
                box = b+offset
                size = box[2:]-box[:2]
                if (np.all(center>=box[:2]-[0,10]) and np.all(center<=box[2:]-[0,.15*size[1]])
                        and size[1] >= .24*h and size[1] > .65*size[0]):
                    boxes.append((value,box))
    return max(boxes,key=lambda row:row[0]) if boxes else None


def _terminal_detector(cap, track, first, fps, free, detector, cancel):
    """Inspect a disappearing patch in its original context, including the next frames."""
    edge,p = track[-1]
    size = float(np.median([row[2] for _,row in track]))
    history = []
    old = None
    for f in range(max(track[0][0],edge-1),min(len(free),edge+1+round(.20*fps))):
        if not free[f]:
            break
        cancel()
        cap.set(cv2.CAP_PROP_POS_FRAMES,first+f)
        ok, frame = cap.read()
        if not ok:
            break
        tiny = cv2.resize(cv2.LUT(frame,_LIFT),(80,48),interpolation=cv2.INTER_AREA)
        if old is not None and cv2.absdiff(tiny,old).mean()>18:
            break
        old = tiny
        found = _region_boxes(frame,p[:2],np.array([4.6,6.4])*size,detector)
        if found is not None:
            history.append((f,*found))
    strong = [(f,v,b) for f,v,b in history if v>=.32]
    if len(strong)<3 or max(v for _,v,_ in strong)<.52:
        return None
    anchor = strong[0][2]
    extra = []
    for f,score,box in strong:
        lo = np.maximum(anchor[:2],box[:2])
        hi = np.minimum(anchor[2:],box[2:])
        overlap = np.maximum(0,hi-lo).prod()/np.prod(anchor[2:]-anchor[:2])
        if overlap<.55:
            return None
        if f>edge:
            offset = .5*(box[:2]+box[2:]-anchor[:2]-anchor[2:])
            extra.append((f,np.r_[p[:2]+offset,size]))
    silhouette = np.median([[b[2]-b[0],b[3]-b[1],.5*(b[0]+b[2])-p[0]] for _,_,b in strong],axis=0)
    return track+extra,silhouette


def _nearby_body(cap, track, first, free, fps, detector, pose, cancel):
    """Check an occluding silhouette after an observed person disappears in low light."""
    edge, last = track[-1]
    if len(free)-edge-1 < .38*fps:
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES,first+edge)
    ok,reference = cap.read()
    if not ok:
        return None
    original = cv2.cvtColor(cv2.LUT(reference,_LIFT),cv2.COLOR_BGR2GRAY)
    h,w = original.shape
    size = np.median([p[2] for _,p in track])
    previous = cv2.resize(original,(80,48),interpolation=cv2.INTER_AREA)
    rows = []
    stride = max(1,round(fps*.11))
    for f in range(edge+1,min(len(free),edge+int(1.12*fps)+1)):
        cancel()
        ok,frame = cap.read()
        if not ok or not free[f]:
            break
        image = cv2.LUT(frame,_LIFT)
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray,(80,48),interpolation=cv2.INTER_AREA)
        if cv2.absdiff(previous,small).mean()>18:
            break
        previous = small
        if (f-edge-1)%stride:
            continue
        delta = cv2.subtract(original,gray)
        delta[delta<18] = 0
        energy = delta[round(.1*h):round(.90*h)].sum(0).astype(np.float32)
        energy = cv2.GaussianBlur(energy[None],(0,0),max(2.,size*.45))[0]
        lo,hi = np.clip(np.rint(last[0]+[-4*size,4*size]).astype(int),0,w)
        if hi<=lo or energy[lo:hi].max()<2.5*h:
            continue
        center = np.array([lo+np.argmax(energy[lo:hi]),.30*h])
        match = _region_boxes(frame,center,size*np.array([3.4,5.3]),detector)
        if match is None:
            continue
        score,box = match
        if score<.34:
            continue
        xy,sc = pose(image,bboxes=[box])
        points = np.c_[xy[0],sc[0]]
        x,y,X,Y = box
        radius = min(.54*(X-x),.18*(Y-y))
        head = np.array([.5*(x+X),y+.12*(Y-y)])
        if y<.025*h and np.count_nonzero(points[:5,2]>.38)<2:
            head[1] = y+.025*(Y-y)
        if points[[5,6,11,12],2].min()>.38:
            shoulders,hips = points[5:7,:2].mean(0),points[11:13,:2].mean(0)
            head = np.clip(shoulders-.48*(hips-shoulders),[x-.08*radius,y-.35*radius],[X,y+.50*(Y-y)])
        rows.append((f,score,box,np.r_[head,radius],points))
    # Only a repeated detector region with independent limb evidence qualifies.
    runs = []
    for row in rows:
        if runs:
            a,b = runs[-1][-1][2],row[2]
            lo,hi = np.maximum(a[:2],b[:2]),np.minimum(a[2:],b[2:])
            if (row[0]-runs[-1][-1][0] <= stride*2 and np.prod(np.maximum(0,hi-lo)) >
                    .48*min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2]))):
                runs[-1].append(row)
                continue
        runs.append([row])
    for run in sorted(runs,key=len,reverse=True):
        if len(run)<3 or max(row[1] for row in run)<.52:
            continue
        samples = [(f,p) for f,_,_,_,p in run if np.count_nonzero(p[5:,2]>.38)>=4]
        if not samples:
            for f,_,box,_,_ in run[:-1]:
                # A fast arm can be blurred on a detector sample but resolve on
                # the intervening native frame. Its neighbors bound this query.
                cancel()
                cap.set(cv2.CAP_PROP_POS_FRAMES,first+f+1)
                ok,frame = cap.read()
                if not ok:
                    continue
                size = box[2:]-box[:2]
                boxes = [box,box+np.r_[-size*.065,size*.065]]
                xy,sc = pose(cv2.LUT(frame,_LIFT),bboxes=boxes)
                stable = sc.min(axis=0)*(np.linalg.norm(xy[0]-xy[1],axis=1)<max(5.,size[0]*.10))
                if np.count_nonzero(stable[5:]>.38)>=4:
                    samples.append((f+1,np.c_[xy.mean(0),stable]))
        if samples:
            return [(f,patch) for f,_,_,patch,_ in run],samples,True
    return None


def _frozen_tail(cap, track, stop, first, fps):
    """A freeze immediately following a brief occlusion keeps the last pose."""
    edge = track[-1][0]
    if not 2 <= stop-edge-1 <= round(.17*fps):
        return 0
    cap.set(cv2.CAP_PROP_POS_FRAMES,first+edge)
    previous = None
    for offset in range(stop-edge):
        ok, frame = cap.read()
        if not ok:
            return 0
        tiny = cv2.resize(cv2.LUT(frame,_LIFT),(100,56),interpolation=cv2.INTER_AREA)
        if previous is not None:
            delta = cv2.absdiff(tiny,previous)
            if offset == 1 and (delta.mean()>12 or np.mean(delta.max(2)>30)>.20):
                return 0
            if offset > 1 and (delta.mean()>1.5 or np.mean(delta.max(2)>12)>.025):
                return 0
        previous = tiny
    return stop-edge-1


def _motion_axes(cap, track, start, stop, native_first, fps):
    """Direction from the head patch into moving foreground, in source pixels."""
    span = max(2,round(.12*fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES,native_first+start)
    pictures = {}
    scale = min(1.,720/max(1.,cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    cursor = start
    axes = []
    for f,(x,y,radius) in track:
        while cursor < min(stop,f+span+1):
            ok,frame = cap.read()
            if not ok:
                return []
            if cursor>=f-span:
                if scale < 1:
                    frame = cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                pictures[cursor] = cv2.LUT(frame,_LIFT)
            cursor += 1
        pictures = {k:im for k,im in pictures.items() if k>=f-span}
        x,y,radius = x*scale,y*scale,radius*scale
        image = pictures[f]
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        h,w = gray.shape
        radius = max(10.,1.10*radius)
        rx,ry = np.maximum(0,np.floor([x-4*radius,y-4*radius]).astype(int))
        X,Y = np.minimum([w,h],np.ceil([x+4*radius,y+4*radius]).astype(int))
        errors = []
        for t in (f-span,f+span):
            if t not in pictures:
                continue
            old = cv2.cvtColor(pictures[t],cv2.COLOR_BGR2GRAY)
            pts = cv2.goodFeaturesToTrack(old,140,.012,max(4,h//36))
            if pts is None or len(pts)<8:
                continue
            now,status,_ = cv2.calcOpticalFlowPyrLK(old,gray,pts,None,winSize=(19,19),maxLevel=3)
            valid = status.ravel()>0
            if valid.sum()<8:
                continue
            mat,keep = cv2.estimateAffinePartial2D(pts[valid],now[valid],ransacReprojThreshold=2.5)
            if mat is None or keep.mean()<.40:
                continue
            mat[:,2] -= [rx,ry]
            warp = cv2.warpAffine(pictures[t],mat,(X-rx,Y-ry),borderMode=cv2.BORDER_REPLICATE)
            error = cv2.absdiff(cv2.GaussianBlur(image[ry:Y,rx:X],(5,5),0),cv2.GaussianBlur(warp,(5,5),0))
            errors.append(error.max(2))
        if not errors:
            continue
        yy,xx = np.ogrid[ry:Y,rx:X]
        dx,dy = (xx-x)/radius,(yy-y)/radius
        distance = np.hypot(dx,dy)
        weight = np.clip(np.mean(errors,axis=0)-13,0,50)*np.exp(-((distance-1.55)/1.1)**2)
        weight *= (distance>.65)&(distance<3.8)&(gray[ry:Y,rx:X]<205)
        total = weight.sum()
        if total<2*radius**2:
            continue
        vector = np.array([(weight*dx).sum(),(weight*dy).sum()])/total
        if np.linalg.norm(vector)>.34:
            axes.append((f,np.arctan2(*vector)))
    return axes


def _bake(out, track, samples, detector, bodies, cameras, K, fps, index, tail, silhouette, motion_axes, face_tail=(), *, contour=False, contacts=(), brace=None, torso_midline=False):
    from scipy.ndimage import gaussian_filter1d, median_filter
    from scipy.spatial.transform import Rotation
    try:
        from . import previs_geometry as geom, previs_portrait_framing as framing
        from .storage import file_hash
    except ImportError:
        import previs_geometry as geom, previs_portrait_framing as framing
        from storage import file_hash
    frames = np.asarray([f for f,_ in track])
    ix = np.arange(frames[0],frames[-1]+tail+1)
    patches = np.asarray([p for _,p in track])
    xy = np.column_stack([np.interp(ix,frames,patches[:,a]) for a in (0,1)])
    xy = gaussian_filter1d(xy, max(.6,fps*.035), axis=0)
    sizes = median_filter(patches[:,2],size=min(7,len(patches))|1,mode='nearest')
    width = np.clip(np.interp(ix,frames,sizes), .72*np.median(sizes), 1.36*np.median(sizes))*1.10
    compact = False
    if silhouette is not None and not samples:
        # A warm hat, scarf and face can form a single region. Constrain its
        # scale by the independently measured width and height of the torso.
        bw,bh,_ = silhouette
        ratio = min(.27*bw,.245*bh)/max(np.median(width),1.)
        width *= np.clip(ratio,.62,1.)
        compact = bw>.63*bh and bh/np.median(width)<5.6
    obs = np.c_[xy,width]
    for n,(f,p) in enumerate(face_tail):
        weight = min(1.,(n+1)/max(2.,.18*fps))
        target = np.array([p[0],p[1],1.09*p[2]])
        obs[f-ix[0]] += weight*(target-obs[f-ix[0]])
    kind = 0
    rest = bodies['joints'][kind]@geom.MODEL_TO_BODY
    face = bodies['vertices'][kind][[332,2800,6260,583,4071]]@geom.MODEL_TO_BODY
    if contacts and contour and len(ix) <= fps * 2.5:
        # During a supported tumble a visible patch can shrink to half of the
        # head as it turns. Preserve perspective from the moving camera and the
        # measured support plane when only patch width suggests a depth change.
        support = [f-ix[0] for run in contacts for f, _, _ in run if ix[0] <= f <= ix[-1]]
        if support and np.ptp(xy[:, 1]) > np.median(width):
            anchor = support[len(support)//2]
            physical = np.ptp(face[:, 0]) * 1.25
            depth = float(np.median(K[ix[support], 0, 0] * physical / obs[support, 2]))
            origin = cameras[ix[anchor], :3, 3]
            bearing = (xy[anchor]-K[ix[anchor], :2, 2])/K[ix[anchor], [0,1],[0,1]]
            support_point = origin + cameras[ix[anchor], :3, :3] @ (np.r_[bearing, 1.] * [1., -1., -1.] * depth)
            directions = cameras[ix, :3, 2]
            measured = np.sum((cameras[ix, :3, 3]-support_point)*directions, axis=1)
            if np.all(measured > depth*.5):
                projected = K[ix, 0, 0] * physical / measured
                obs[:, 2] = np.clip(obs[:, 2], projected * .985, projected * 1.015)
    # A blob alone has no orientation. Use only observed shoulder-to-hip directions.
    angles, handedness = [], []
    for f,kp in samples:
        shoulders, hips = kp[5:7], kp[11:13]
        if max(shoulders[:,2]) < .32 or max(hips[:,2]) < .32:
            continue
        axis = hips[np.argmax(hips[:,2]),:2]-shoulders[np.argmax(shoulders[:,2]),:2]
        if torso_midline and min(hips[:,2].min(),shoulders[:,2].min())>.16:
            axis = hips[:,:2].mean(0)-shoulders[:,:2].mean(0)
        if np.linalg.norm(axis)>np.median(width)*.65:
            angles.append((f,np.arctan2(axis[0],axis[1])))
            if min(shoulders[:,2])>.40:
                across = shoulders[0,:2]-shoulders[1,:2]
                handedness.append(across[0]*axis[1]-across[1]*axis[0])
    if angles:
        ts, roll = np.asarray(angles).T
        roll = gaussian_filter1d(np.interp(ix,ts,np.unwrap(roll)), max(1.,fps*.1))
        if len(motion_axes)>=max(4,.24*fps) and np.any(np.cos(roll)<.65):
            # For a tumbling, partly occluded subject the pose model often flips
            # its torso upside down or vertical. Use the measured local silhouette
            # throughout the motion and blend joints only near agreeing anchors.
            optical_t,phi = np.asarray(motion_axes).T
            optical_roll = np.interp(ix,optical_t,np.unwrap(phi))
            difference = np.angle(np.exp(1j*(roll-optical_roll)))
            proximity = np.min(np.abs(ix[:,None]-ts),axis=1)
            weight = .42*np.clip(1-proximity/(.18*fps),0,1)*np.clip(1-np.abs(difference)/1.45,0,1)
            roll = gaussian_filter1d(optical_roll+weight*difference,max(1.,fps*.075))
    else:
        angle = np.clip(np.arctan2(silhouette[2],.43*silhouette[1]),-.38,.38) if compact else 0.
        roll = np.full(len(ix),angle)
    if contour and motion_axes:
        # In a monochrome silhouette, the independently moving torso still
        # supplies a tilt even when neither hip keypoint resolves.
        ts, phi = np.asarray(motion_axes).T
        raw_phi = np.unwrap(phi)
        if len(phi)>=5 and not angles:
            # A moving hand can shift the foreground centroid past the shoulder.
            # Follow sustained torso turns and reject isolated changes in direction.
            raw_phi = median_filter(raw_phi, size=5, mode='nearest')
        phi = np.interp(ix, ts, raw_phi)
        if angles:
            pose_t = np.asarray(angles)[:,0]
            gap = np.min(np.abs(ix[:,None]-pose_t),axis=1)
            w = .65*np.clip(1-gap/(.22*fps),0,1)
            phi += w*np.angle(np.exp(1j*(roll-phi)))
        roll = gaussian_filter1d(phi, max(.8, fps*.055), mode='nearest')
    normal = cameras[ix,:3,:3]@Rotation.from_euler('z',roll[:,None]).as_matrix()
    if len(handedness)>=2 and np.median(handedness)<-np.median(width)**2*.2:
        normal = normal@Rotation.from_euler('y',np.pi).as_matrix()
    rotations = np.repeat(normal[:,None],24,axis=1)
    if (compact or (len(angles)>=2 and np.median(np.abs(np.sin(roll)))>.33)) and not contour:
        # In a rolling body, an unobserved extended leg is a poor default:
        # keep the limb lengths while tucking knees in the sagittal plane.
        for joint,angle in ((1,-55),(2,-63),(4,53),(5,60),(7,53),(8,60)):
            rotations[:,joint] = normal@Rotation.from_euler('x',angle,degrees=True).as_matrix()
    for j, child in ((16,18),(17,19)):
        arm = rest[child]-rest[j]
        axis = np.array([.24*np.sign(arm[0]),-1.,.20])
        turn = Rotation.align_vectors([axis/np.linalg.norm(axis)],[arm/np.linalg.norm(arm)])[0].as_matrix()
        for limb in (j,child,child+2,child+4):
            rotations[:,limb] = normal@turn
    # Inferred limbs may rotate only when the two endpoint joints were measured.
    for j,child,a,b in ((1,4,11,13),(2,5,12,14),(4,7,13,15),(5,8,14,16),
                         (16,18,5,7),(17,19,6,8),(18,20,7,9),(19,21,8,10)):
        vectors = [(f,kp[b,:2]-kp[a,:2]) for f,kp in samples if min(kp[a,2],kp[b,2])>.35]
        if not vectors:
            continue
        ts = np.asarray([f for f,_ in vectors])
        directions = np.unwrap([np.arctan2(-v[1],v[0]) for _,v in vectors])
        screen = gaussian_filter1d(np.interp(ix,ts,directions), max(1.,fps*.09))
        rest_axis = rest[child]-rest[j]
        for i,angle in enumerate(screen):
            strength = float(np.clip(1-np.min(abs(ts-ix[i]))/(.24*fps),0,1))
            if strength == 0:
                continue
            target = cameras[ix[i],:3,:3]@np.array([np.cos(angle),np.sin(angle),0.])
            delta = Rotation.align_vectors([target],[(rotations[i,j]@rest_axis)/np.linalg.norm(rest_axis)])[0]
            rotations[i,j] = Rotation.from_rotvec(delta.as_rotvec()*strength).as_matrix()@rotations[i,j]
    if brace:
        try:from . import previs_dim_brace
        except ImportError:import previs_dim_brace
        rotations = previs_dim_brace.apply(rotations,obs,brace[0],brace[1],ix,cameras[ix],rest,fps)
        contacts = brace[1]
    roots = framing.frame_roots(rotations, rest, face.mean(0), np.ptp(face[:,0])*1.25,
                                obs,cameras[ix],K[ix])
    if contacts:
        try:from .previs_dim_silhouette import fit_contacts
        except ImportError:from previs_dim_silhouette import fit_contacts
        rotations = fit_contacts(rotations,roots,rest,ix,cameras[ix],K[ix],contacts,fps)
    name = out/f'dark-body-{index}-{ix[0]}'
    evidence = name.with_suffix('.observed.npz')
    np.savez_compressed(evidence,frames=frames,patches=patches,
                        pose_indices=np.asarray([f for f,_ in samples],int),
                        keypoints=np.asarray([kp for _,kp in samples]),motion_axes=np.asarray(motion_axes))
    dest = name.with_suffix('.npz')
    np.savez_compressed(dest,indices=ix,root_positions=roots,world_rotations=rotations,portrait_framing=obs)
    return dict(id='0',kind='BASE_1',color_id='1',schematic=True,dark_body=True,
                raw=str(evidence),raw_sha256=file_hash(evidence),data=str(dest),
                presence={'visible_range':[int(ix[0]),int(ix[-1])+1]},
                hand_supports=[dict(frame=int(run[len(run)//2][0]), pixels=np.median([pair for _,pair,_ in run],axis=0).tolist())
                               for run in contacts],
                quality=dict(median_error_px=None,observed_patches=len(track),body_samples=len(samples),held_tail=tail,
                             silhouette_box=list(silhouette) if silhouette is not None else None,
                             directional_samples=len(motion_axes), measured_face_tail=len(face_tail),
                             foreground_contour=contour, measured_support_frames=sum(len(run) for run in contacts),
                             detector_support=detector,unobserved_frames=len(ix)-len(samples),
                             mode='tracked low-light silhouette; unobserved limbs and depth approximate'))


def _handover_face(folder, track, entries, stop, cap, native_first, fps, bridge=None):
    try:
        from .storage import read_json
        from .previs_dim_faces import terminal_portrait
    except ImportError:
        from storage import read_json
        from previs_dim_faces import terminal_portrait
    nearby = [(f,person) for f,person in entries if 0<f-track[-1][0]<=.45*fps and f<stop]
    if len(nearby)!=1:
        return []
    entry,person = nearby[0]
    tracks = read_json(folder/'people.json',{}) or {}
    people = read_json(folder/'people-result.json',{}) or {}
    at = round(entry*tracks.get('fps',fps)/fps)
    rows = [r for r in people.get('results',[]) if str(r.get('person_id'))==str(person)
            and r.get('review_data_path') and r['first']-1<=at<=r['end']+1]
    if len(rows)!=1:return []
    row = rows[0]
    try:
        with np.load(Path(row['review_data_path'])/'projection-data.npz',allow_pickle=False) as archive:
            k = archive['keypoints']
            if k.shape[1:]!=(17,3) or not len(k):return []
            face = k[np.clip(at-row['first'],0,len(k)-1),:5]
    except (KeyError,OSError,ValueError,zipfile.BadZipFile):
        return []
    good = np.isfinite(face).all(1) & (face[:,2]>.36)
    if sum(good)<2:return []
    found = terminal_portrait(cap,native_first,track,entry,np.median(face[good,:2],axis=0),fps,bridge)
    if bridge:
        bridge['source_person_id'] = str(person)
    return found


def recover(folder, out, actors, bodies, cameras, Ks, fps, cancel, *, source=None, first=0, empty_source=None):
    """Return additional actors only inside uncovered intervals of the original shot."""
    try:
        from .runtime import runtime_root
        from .storage import read_json,atomic_json,file_hash
    except ImportError:
        from runtime import runtime_root
        from storage import read_json,atomic_json,file_hash
    free = np.ones(len(cameras),bool)
    ordinary_entries = {}
    for actor in actors:
        with np.load(actor['data'],allow_pickle=False) as motion:
            ix = motion['indices']
        if len(ix):
            free[ix[0]:ix[-1]+1] = False
            ids = actor.get('source_person_ids',[])
            if len(ids)==1 and not actor.get('schematic'):
                ordinary_entries[(int(ix[0]),str(ids[0]))] = actor
    if np.count_nonzero(free) < max(5,.29*fps):
        return []
    folder,out = Path(folder),Path(out)
    if (read_json(folder/'people-focus.json',{}) or {}).get('suppressed_ids'):
        return []
    model_root = runtime_root()/'models/checkpoints'
    checkpoint = model_root/'rtmpose/rtmpose-m.onnx'
    if not checkpoint.is_file():
        return []
    media = folder/'input.mp4'
    cap = cv2.VideoCapture(str(media))
    try:
        # A cheap shot-level exposure check avoids an inference pass on regular footage.
        try:
            from .people_low_light import exposure
        except ImportError:
            from people_low_light import exposure
        if exposure(cap,len(free)) is None:
            return []
        native_first = 0
        if source:
            original = cv2.VideoCapture(str(source))
            if (original.isOpened() and int(original.get(cv2.CAP_PROP_FRAME_COUNT)) >= first+len(free)
                    and abs(original.get(cv2.CAP_PROP_FPS)-fps)<.02
                    and all(cap.get(prop)==original.get(prop) for prop in
                            (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))):
                cap.release()
                cap = original
                media = Path(source)
                native_first = int(first)
            else:
                original.release()
        history_path = folder/'people-detections.json'
        media_stat = media.stat()
        try:
            from . import previs_dim_camera
        except ImportError:
            import previs_dim_camera
        cuts = sorted(previs_dim_camera.inner_cuts(folder/'input.mp4'))
        source_key = (str(media.resolve()),media_stat.st_size,media_stat.st_mtime_ns,native_first,float(fps),cuts)
        signature = hashlib.sha256(repr(source_key).encode()+free.tobytes())
        if history_path.is_file():
            signature.update(file_hash(history_path).encode())
        cache = out/('silhouette-observations-v5-'+signature.hexdigest()[:20]+'.json')
        old = read_json(cache,None)
        candidates = []
        checkpoint_yolo = model_root/'yolo/yolov8x.pt'
        model_bank = {}
        def models():
            if 'pose' not in model_bank:
                from rtmlib import RTMPose
                model_bank['pose'] = RTMPose(str(checkpoint),device='cpu')
            return model_bank['pose']
        def yolo():
            if 'det' not in model_bank:
                import torch
                from ultralytics import YOLO
                requested = (read_json(folder/'job.json',{}) or {}).get('device','cuda')
                model_bank['det'] = (YOLO(checkpoint_yolo),0 if requested=='cuda' and torch.cuda.is_available() else 'cpu')
            return model_bank['det']
        def keypoints(im,bboxes):
            return models()(im,bboxes=bboxes)
        if old is None:
            tracks = _track_patches(cap,free,fps,cancel,native_first,set(cuts))
            tracks = [track for track in tracks if _independent_motion(cap,track,native_first)]
            history = read_json(history_path,[]) or []
            if tracks:
                pose, detector = models(), yolo
                for track in tracks:
                    shot_end = next((c for c in cuts if c>track[-1][0]),len(free))
                    valid = free[:shot_end]
                    local_history = history[:int(np.ceil(shot_end*30/fps))]
                    measured = _observe(cap,track,pose,local_history,fps,cancel,native_first)
                    silhouette = None
                    if measured is not None and measured[1] and not measured[0]:
                        boxes = _matching_boxes(track,local_history,fps)
                        silhouette = np.median([b for _,_,b in boxes],axis=0)
                    if (measured is None and len(track)>=max(10,.55*fps)
                            and (model_root/'yolo/yolov8x.pt').is_file()):
                        continuation = _terminal_detector(cap,track,native_first,fps,valid,detector,cancel)
                        if continuation is not None:
                            track,silhouette = continuation
                            measured = [],True
                    if measured is not None:
                        samples,has_detector = measured
                        candidates.append((track,samples,has_detector,silhouette))
                        if has_detector and (model_root/'yolo/yolov8x.pt').is_file():
                            nearby = _nearby_body(cap,track,native_first,valid,fps,detector,pose,cancel)
                            if nearby is not None:
                                candidates.append((*nearby,None))
            atomic_json(cache,[[[(f,p.tolist()) for f,p in track],[(f,k.tolist()) for f,k in samples],detector,
                                silhouette.tolist() if silhouette is not None else None]
                               for track,samples,detector,silhouette in candidates])
        else:
            candidates = [([(f,np.asarray(p)) for f,p in track],[(f,np.asarray(k)) for f,k in samples],detector,silhouette)
                          for track,samples,detector,silhouette in old]
        restored = []
        accepted = []
        for track,samples,detector,silhouette in sorted(candidates,key=lambda v:-(v[2]+len(v[1])+.15*len(v[0]))):
            if samples and not detector:
                measured = [p[2] for f,p in track if any(f==t for t,_ in samples)]
                # A similarly colored hand can cross the head path during a
                # tumble. A long weak prefix may not pass a half-size change.
                if measured:
                    earliest = samples[0][0]
                    for j in range(len(track)-1,0,-1):
                        f,p = track[j-1]
                        if f<earliest and p[2]<.55*np.median(measured):
                            track = track[j:]
                            break
            start,end = track[0][0],track[-1][0]+1
            if not free[start:end].all():
                continue
            stop = next((c for c in cuts if c>=end),len(cameras))
            tail = _frozen_tail(cap,track,stop,native_first,fps)
            if not free[end:end+tail].all():
                tail = 0
            axes = (_motion_axes(cap,track,start,end+tail,native_first,fps)
                    if len(samples)>=2 and not detector else [])
            bridge = {}
            face_tail = (_handover_face(folder,track,ordinary_entries,stop,cap,native_first,fps,bridge)
                         if detector and not samples and not tail else [])
            if bridge:
                ordinary_entries[(bridge['entry'],bridge['source_person_id'])]['dark_face_entry'] = bridge
            accepted.append([track,samples,detector,silhouette,tail,axes,face_tail,False])
            free[start:end+tail] = False
        # The warm-patch pass cannot propose a grayscale performer. Inspect only
        # remaining shot-local gaps, and require independent person evidence.
        try:
            from . import previs_dim_silhouette as dim, previs_dim_entry as dim_entry
        except ImportError:
            import previs_dim_silhouette as dim
            import previs_dim_entry as dim_entry
        bounds = sorted({0,len(free),*cuts,*map(int,np.flatnonzero(free[1:]!=free[:-1])+1)})
        for start,stop in zip(bounds,bounds[1:]):
            if not free[start] or stop-start < max(8,.35*fps) or not checkpoint_yolo.is_file():
                continue
            cache_path = out/('dim-contour-v3-'+signature.hexdigest()[:20]+f'-{start}-{stop}.json')
            cached = read_json(cache_path, None)
            if cached is None:
                result = dim.observe(cap,start,stop,native_first,fps,yolo,keypoints,cancel)
                if result is None:
                    result = dim_entry.observe(cap,start,stop,native_first,fps,yolo,keypoints,cancel)
                cached = [] if result is None else [[(f,p.tolist()) for f,p in result[0]],
                           [(int(f),k.tolist()) for f,k in result[1]], [(int(f),float(v)) for f,v in result[2]]]
                atomic_json(cache_path,cached)
            if not cached:
                continue
            path=[(f,np.asarray(p)) for f,p in cached[0]]
            joints=[(f,np.asarray(k)) for f,k in cached[1]]
            measurements=list(cached[2])
            next_actor = next((entry for entry in accepted if entry[0][0][0]==stop),None)
            if (next_actor is not None and stop not in cuts and not next_actor[7] and
                    dim.join(cap, path, next_actor[0], native_first, fps)):
                moving = _motion_axes(cap,path,path[0][0],stop,native_first,fps)
                if len(moving)>=max(4, .40*len(path)):
                    measurements=moving
                next_actor[0] = path+next_actor[0]
                next_actor[1] = joints+next_actor[1]
                next_actor[2] = True
                next_actor[5] = measurements+next_actor[5]
                next_actor[7] = True
            else:
                accepted.append([path,joints,True,None,0,measurements,[],True])
        try:
            from . import previs_dim_passage
        except ImportError:
            import previs_dim_passage
        paired_front = previs_dim_passage.merge(cap,native_first,fps,len(cameras),accepted,cuts,yolo,keypoints,cancel,
                out/('dim-passage-v1-'+signature.hexdigest()[:20]+'.json'),read_json,atomic_json) if checkpoint_yolo.is_file() else None
        for record in accepted:
            track,samples,detector,silhouette,tail,axes,face_tail,contour = record
            brace = None
            if samples and not contour and not face_tail:
                try:from . import previs_dim_brace
                except ImportError:import previs_dim_brace
                brace=previs_dim_brace.observe(cap,track,samples,native_first,fps,keypoints,cancel)
            restored.append(_bake(out,track,samples,detector,bodies,cameras,Ks,fps,len(restored),
                                  tail,silhouette,axes,face_tail,contour=contour,
                                  brace=brace,torso_midline=record is paired_front,
                                  contacts=dim.contact_observations(cap,track,native_first,fps) if contour else ()))
            if record is paired_front:
                used = {str(a.get('color_id',a.get('id','0'))) for a in actors} | {'0','1'}
                identity = str(next(i for i in range(2,len(used)+3) if str(i) not in used))
                restored[-1].update(id=identity,color_id=identity)
                restored[-1]['quality']['paired_upright_passage']=True
            if brace:
                for mark,run in zip(restored[-1]['hand_supports'],brace[1]):
                    mark['rim']=previs_dim_brace.rim_profile(cap,native_first,mark,run)
                    mark['contact_frames']=[int(f) for f,_,_ in run]
        if (empty_source is not None and source and media==Path(source)
                and not actors and not restored and checkpoint_yolo.is_file()):
            spans=[(lo,hi) for lo,hi in zip([0,*cuts],[*cuts,len(free)]) if hi-lo>=max(8,round(.36*fps))]
            if spans:
                empty_source.append((media,native_first,spans,signature.hexdigest()[:20],checkpoint_yolo,checkpoint))
        return restored
    finally:
        cap.release()
