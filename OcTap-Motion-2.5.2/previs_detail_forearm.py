"""Isolated forearms entering frame to manipulate a measured prop.

The original character supplies the entire arm. Only a corroborated close-up
without credible torso evidence can supersede spurious full-body tracks.
"""
import numpy as np


def _view(model, image, grid, flip):
    import cv2
    if __package__:
        from .compute_devices import predict_on_cpu
    else:
        from compute_devices import predict_on_cpu
    result = predict_on_cpu(model, cv2.flip(image, 1) if flip else image,
                            imgsz=640, conf=.012, iou=.65, verbose=False, max_det=25)[0]
    if result.masks is None:
        return []
    rows = []
    for cls, prob, polygon in zip(result.boxes.cls, result.boxes.conf, result.masks.xy):
        if len(polygon)<3 or not np.isfinite(polygon).all():
            continue
        points = polygon / image.shape[1::-1]
        if flip:
            points[:,0] = 1.-points[:,0]
        mask = cv2.fillPoly(np.zeros(grid[::-1], 'uint8'), [np.rint(points*grid).astype('int32')], 1)
        rows.append((result.names[int(cls)], float(prob), mask))
    return rows


def _paired(a, b):
    # A head or another well-supported body part makes an isolated arm unsafe.
    if any(k not in ('hand','arm','umbrella') and p>.32 and m.mean()>.025 for k,p,m in a+b):
        return None
    pairs = {}
    for key, p, m in a:
        if key not in ('hand','arm','umbrella'):
            continue
        for other,q,n in b:
            if other!=key:
                continue
            common = m & n
            iou = common.sum()/max(1,(m | n).sum())
            if iou < .65:
                continue
            if key=='umbrella' and (max(p,q)<.32 or common.mean()<.06):
                continue
            score = iou * np.sqrt(p*q)
            # A partly cropped stationary grip may be much smaller than the
            # visible forearm. Keep it separate from the main arm candidates.
            if key=='hand' and score>=.022 and .002<common.mean()<.16:
                pairs.setdefault('palms',[]).append((score,common))
            if key!='umbrella' and not .012<common.mean()<.23:
                continue
            if key!='umbrella':
                if score>=.022:
                    pairs.setdefault('limbs',[]).append((score,common))
            elif key not in pairs or score>pairs[key][0]:
                pairs[key] = (score, common)
    return pairs


def _radial(gray, mask):
    """Fit a spoke intersection from independent long edges, rejecting parallel folds."""
    import cv2
    segments = cv2.createLineSegmentDetector(0).detect(gray)[0]
    if segments is None:
        return None
    scale = min(gray.shape)
    segments = segments.reshape(-1,2,2)
    x,y = segments.mean(1).astype(int).T
    segments = segments[mask[y,x]>0]
    delta = segments[:,1]-segments[:,0]
    lengths = np.linalg.norm(delta,axis=1)
    keep = np.argsort(-lengths)[:25]
    keep = keep[lengths[keep]>.16*scale]
    if len(keep)<8:
        return None
    normals = (delta[keep,::-1]/lengths[keep,None])*[1.,-1.]
    offset = np.sum(normals*segments[keep,0],axis=1)
    i,j = np.where(np.triu(abs(normals@normals.T)<.91,1))
    if not len(i):
        return None
    pairs = np.stack((i,j),axis=1)
    pts = np.linalg.solve(normals[pairs],offset[pairs][...,None])[:,:,0]
    inliers = abs(pts@normals.T-offset)<scale*.025
    best = inliers[np.argmax(inliers.sum(1))]
    if best.sum()<8:
        return None
    point = np.linalg.lstsq(normals[best],offset[best],rcond=None)[0]
    if np.any(point<0) or np.any(point>=mask.shape[::-1]):
        return None
    rays = segments[keep].mean(1)-point
    angle = np.arctan2(rays[:,1],rays[:,0])
    sectors = len(np.unique(np.rint(angle[best]*6/np.pi).astype(int)%12))
    return (point,sectors) if sectors>=5 else None


def _shaft(gray, hub, direction):
    """Locate a dark rod with bilateral contrast. Fine seams alone lack the required width."""
    import cv2
    scale = min(gray.shape)
    center = np.arctan2(*direction[::-1])
    angles = center+np.linspace(-.65,.65,151)
    unit = np.c_[np.cos(angles),np.sin(angles)]
    across = unit[:,::-1]*[-1,1]
    pts = hub+unit[:,None,:]*np.arange(.24*scale,np.hypot(*gray.shape),3)[:,None]

    def sample(distance):
        coords = pts+across[:,None,:]*(distance*scale)
        return cv2.remap(gray,coords.astype('float32'),None,cv2.INTER_LINEAR,borderValue=128).astype(float)

    core = (sample(0)+sample(-.009)+sample(.009))/3
    contrast = np.minimum(sample(-.044),sample(.044))-core
    valid = (contrast>18) & (core<75)
    scores = np.sum((valid+.3*(core<60))*np.exp(-abs(angles[:,None]-center)*.6),axis=1)
    k = np.argmax(scores)
    inside = np.all((pts[k]>=0)&(pts[k]<gray.shape[::-1]),axis=1)
    support = np.flatnonzero(valid[k] & inside)
    if 3*len(support)<.12*scale:
        return None
    return pts[k,support[-1]]


def _arm(mask, side):
    """Follow the longest entry from one edge. Distal and proximal sections must be distinct."""
    import cv2
    cloud = np.column_stack(np.where(mask)[::-1])
    axis = side%2
    scale = min(mask.shape)
    along = cloud[:,axis] if side<2 else mask.shape[1-axis]-1-cloud[:,axis]
    depth = np.quantile(along,.98)
    if depth<.30*scale or along.min()>.02*scale:
        return None
    base = cloud[along<.12*depth]
    tip = cloud[along>.92*depth]
    if len(base)<8 or len(tip)<4:
        return None
    proximal = np.median(base,axis=0)
    distal = np.median(tip,axis=0)
    mid = cloud[(along>.43*depth)&(along<.57*depth)]
    if len(mid)<8:
        return None
    # A second hand may share the corner. Keep only the branch that reaches the distal end.
    across = 1-axis
    if np.ptp(mid[:,across])>.78*depth:
        mid = mid[abs(mid[:,across]-distal[across])<.42*depth]
        if len(mid)<8 or abs(proximal[across]-distal[across])>.65*depth:
            return None
        proximal[across] = 2*np.median(mid[:,across])-distal[across]
    width = np.ptp(np.quantile(mid[:,across],[.1,.9]))
    if not .04*scale<width<.74*depth:
        return None
    contour = max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    ring = contour[:,0]
    ring = np.roll(ring,-np.argmin(np.linalg.norm(ring-proximal,axis=1)),axis=0)
    outline = ring[np.arange(96)*len(ring)//96]
    direction = distal-proximal
    wrist = distal-.76*width*direction/np.linalg.norm(direction)
    return np.array([proximal,distal]),wrist,outline


def _frame(index, gray, pairs):
    if not pairs or 'umbrella' not in pairs:
        return None
    score,mask = pairs['umbrella']
    cloud = np.column_stack(np.where(mask)[::-1])
    spoke = _radial(gray,mask)
    arms = {}
    for confidence,limb in pairs.get('limbs',()):
        for side in range(4):
            result = _arm(limb,side)
            if result is None:
                continue
            # Prefer a longer measured section over a clipped second hand.
            # Within a similar reach use the stronger mirrored mask.
            def merit(score, ends, *_):
                return np.linalg.norm(ends[1]-ends[0])*score**.2
            if side not in arms or merit(confidence,*result)>merit(*arms[side]):
                arms[side] = (confidence,*result)
    # The tip of a narrow, folded canopy is its extreme away from the arm.
    if spoke is None and pairs.get('limbs'):
        # A cropped palm can locate the far tip even if it gives no arm axis.
        limb = max(pairs['limbs'],key=lambda pair:pair[0])[1]
        edge = np.median(np.column_stack(np.where(limb)[::-1]),axis=0)
        far = np.linalg.norm(cloud-edge,axis=1)
        hub = np.median(cloud[far>=np.quantile(far,.995)],axis=0)
    elif spoke is not None:
        hub = spoke[0]
    else:
        return None
    return dict(i=index,mask=mask,gray=gray,hub=hub,arms=arms,area=mask.mean(),
                sectors=spoke[1] if spoke else 0,score=score,palms=pairs.get('palms',()))

def _interpolate(indices, values, target):
    values = np.asarray(values)
    result = [np.interp(target,indices,v) for v in values.reshape(len(values),-1).T]
    return np.float32(np.stack(result,axis=1).reshape((len(target),*values.shape[1:])))


def _bridge(rows, start, end):
    """Check a mask dropout against independent texture tracks near the moving end."""
    import cv2
    samples = [r for r in rows if start[0]<=r['i']<=end[0]]
    if len(samples)<3:
        return None
    previous = samples[0]['gray']
    scale = min(previous.shape)
    mask = cv2.fillPoly(np.zeros_like(previous),[start[3].astype('int32')],255)
    cloud = np.column_stack(np.where(mask)[::-1])
    x,y = cloud[np.linalg.norm(cloud-start[1][1],axis=1)>.28*scale].T
    mask[y,x] = 0
    points = cv2.goodFeaturesToTrack(previous,60,.006,3,mask=mask)
    if points is None or len(points)<6:
        return None
    path = [points]
    for row in samples[1:]:
        gray = row['gray']
        after,ok,_ = cv2.calcOpticalFlowPyrLK(previous,gray,points,None)
        if after is None:
            return None
        back,valid,_ = cv2.calcOpticalFlowPyrLK(gray,previous,after,None)
        if back is None:
            return None
        keep = (ok[:,0]!=0) & (valid[:,0]!=0) & (np.linalg.norm(back-points,axis=2)[:,0]<1.8)
        if keep.sum()<6:
            return None
        points = after[keep]
        path = [p[keep] for p in path]+[points]
        previous = gray
    offset = end[1][1]-start[1][1]
    if np.median(np.linalg.norm(path[-1]-path[0]-offset,axis=2))>.06*scale:
        return None
    # Return the motion beyond linear interpolation, pinned at both observations.
    shift = np.median((np.asarray(path)-path[0])[:,:,0],axis=1)
    return {r['i']:d-shift[-1]*(r['i']-start[0])/(end[0]-start[0])
            for r,d in zip(samples[1:-1],shift[1:-1])}


def _grip(rows, rod, primary, tips, side, fps, ratio):
    """A second, edge-clipped palm must reach the butt independently of the pusher."""
    if side not in (0,2):
        return {}
    grip,free = [],[]
    for row in rows:
        i = row['i']
        base,end = rod[i,:4].reshape(2,2)
        delta = end-base
        length = np.linalg.norm(delta)
        scale = min(row['gray'].shape)
        if length<.45*scale:
            continue
        direction = delta/length
        normal = direction[::-1]*[-1,1]
        pushing = primary[0]<=i<=primary[-1]
        contacts = []
        exits = []
        for score,mask in row.get('palms',()):
            pts = np.column_stack(np.where(mask)[::-1])
            if not len(pts):
                continue
            edges = np.c_[pts,np.asarray(mask.shape[::-1])-1-pts]
            if edges.min()>.02*scale:
                continue
            dist = (pts-end)@direction
            cross = (pts-end)@normal
            near = dist[(abs(cross)<.033*scale)&(abs(dist)<.24*scale)]
            if len(near)>=.0005*scale**2 and near.max()>-.025*scale:
                independent = not pushing
                if pushing:
                    tip = tips[i-primary[0]]
                    independent = (np.linalg.norm(tip-end)>.25*scale and
                                   np.min(np.linalg.norm(pts-tip,axis=1))>.07*scale)
                contacts.append((score,1.+np.median(near)/length,independent))
            elif (edges[:,side].min()<.015*scale and score>.04
                  and np.min(np.linalg.norm(pts-end,axis=1))>.075*scale):
                span = edges[:,side]
                tip = np.median(pts[span>=np.quantile(span,.90)],axis=0)
                exits.append((score,tip))
        if contacts:
            _,position,separate = max(contacts)
            grip.append((i,position,separate))
        if exits:
            free.append((i,max(exits,key=lambda q:q[0])[1]))
    # Exposures without the moving arm, or separate palms visible at
    # once, disambiguate a single long hand crossing the terminal zone.
    if len(grip)<5:
        return {}
    groups = np.split(np.arange(len(grip)),np.flatnonzero(np.diff([q[0] for q in grip])>.32*fps)+1)
    keep = [grip[k] for group in groups if len(group)>=3 for k in group]
    if len(keep)<5 or sum(row[2] for row in keep)<4:
        return {}
    times,positions,_ = zip(*keep)
    # A separate hand must be present while the main sleeve is pushed.
    if sum(primary[0]<=i<=primary[-1] and separate for i,_,separate in keep)<3:
        return {}
    result = dict(grip_indices=np.asarray(times),grip_t=np.asarray(positions),grip_fps=float(fps))
    tail = [(i,p) for i,p in free if i>=primary[-1]-.25*fps]
    if (len(tail)>=3 and abs(tail[0][0]-primary[-1])<=.26*fps
            and max(np.diff([i for i,p in tail]))<=.32*fps
            and tail[-1][0]>=len(rod)-1-.20*fps
            and np.linalg.norm(tail[0][1]-tips[-1])<.35*scale):
        result.update(exit_indices=np.array([i for i,p in tail]),exit_uv=np.array([p for i,p in tail])*ratio)
    return result


def _plan(rows, count, fps, size):
    """Require both a real unfolding and independent limb/shaft agreement during it."""
    if len(rows)<9 or rows[0]['i']>.18*fps or rows[-1]['i']<count-1-.18*fps:
        return None
    grid = np.array(rows[0]['gray'].shape[::-1])
    scale = min(grid)
    ticks = np.array([r['i'] for r in rows])
    if np.max(np.diff(ticks))>.32*fps:
        return None
    area = np.array([r['area'] for r in rows])
    spokes = np.array([r['sectors'] for r in rows])
    edge = max(3,len(rows)//6)
    # This is a shape transition, not a zoom of an open canopy.
    closed,opened = np.median(area[:edge]),np.median(area[-edge:])
    if (opened<2.3*closed or np.median(spokes[:edge]) or np.median(spokes[-edge:])<7
            or np.median([r['score'] for r in rows])<.42):
        return None
    aperture = np.clip((area-closed)/(opened-closed),0.,1.)
    if np.max(np.maximum.accumulate(aperture)-aperture)>.30:
        return None
    # The image edge must have a persistent, single direction of entry.
    side = max(range(4),key=lambda s:sum(s in row['arms'] for row in rows))
    seeds = [r['arms'][side][1][0]-r['hub'] for r in rows
             if side in r['arms'] and not r['sectors']]
    if len(seeds)<3:
        return None
    direction = np.median(seeds,axis=0)
    if np.linalg.norm(direction)<.35*scale:
        return None
    exposures,axes,contact = [],[],[]
    for row in rows:
        grip = _shaft(row['gray'],row['hub'],direction)
        if grip is None:
            continue
        delta = grip-row['hub']
        length = np.linalg.norm(delta)
        if length<.45*scale:
            continue
        axis = delta/length
        exposures.append(row['i'])
        # The cloth's observable half-width perpendicular to the shaft.
        cross = np.array([-axis[1],axis[0]])
        span = np.column_stack(np.where(row['mask'])[::-1])@cross
        axes.append([*row['hub'],*grip,.5*np.ptp(np.quantile(span,[.002,.998]))])
        if side in row['arms']:
            score,ends,wrist,outline = row['arms'][side]
            offset = ends[1]-row['hub']
            near = abs(offset@cross)<.13*scale and .02<offset@axis/length<1.08
            contact.append((row['i'],ends,wrist,outline,score,near))
    if (len(axes)<.72*len(rows) or exposures[0]>.18*fps or exposures[-1]<count-1-.18*fps
            or np.max(np.diff(exposures))>.32*fps
            or len(contact)<6):
        return None
    periods = [[]]
    verified = {}
    for sample in contact:
        if periods[-1]:
            prev = periods[-1][-1]
            gap = (sample[0]-prev[0])/fps
            if gap>.55 or np.linalg.norm(sample[1][1]-prev[1][1])>.16*scale:
                periods.append([])
            elif gap>.3:
                motion = _bridge(rows,prev,sample)
                if motion is None:
                    periods.append([])
                else:
                    verified.update(motion)
        periods[-1].append(sample)
    track = max(periods,key=len)
    t,ends,wrists,outlines,scores,near = zip(*track)
    middle = ticks[np.argmax(aperture>=.5)]
    if (len(t)<6 or np.median(scores)<.045 or not t[0]<middle<t[-1]
            or sum(near)<.5*len(t) or sum(n and abs(i-middle)<.26*fps for i,n in zip(t,near))<2):
        return None
    # A static hand coincident with the rod is insufficient. Require visible
    # motion toward the crown while the cloth actually expands.
    trajectories = _interpolate(exposures,axes,t)
    delta = trajectories[:,2:4]-trajectories[:,:2]
    offset = np.asarray(ends)[:,1]-trajectories[:,:2]
    along = np.sum(offset*delta,axis=1)/np.sum(delta*delta,axis=1)
    phase = np.interp(t,ticks,aperture)
    before = along[np.asarray(near)&(phase<.2)]
    after = along[np.asarray(near)&(phase>.75)&(np.asarray(t)<middle+.85*fps)]
    if len(before)<2 or len(after)<2 or np.median(before)-np.median(after)<.15:
        return None
    # Only interpolate across short, bounded gaps in the entering limb.
    ratio = np.array(size)/grid
    indices = np.arange(t[0],t[-1]+1)
    def limb(values):
        return _interpolate(t,values,indices)
    smooth = np.array([np.median(axes[max(0,i-1):i+2],axis=0) for i in range(len(axes))])
    if np.max(np.linalg.norm(np.diff(smooth[:,:2],axis=0),axis=1))>.19*scale:
        return None
    full = _interpolate(exposures,smooth,np.arange(count))
    extra = _grip(rows,full,indices,limb(ends)[:,1],side,fps,ratio)
    full[:,:4] *= np.tile(ratio,2)
    full[:,4] *= ratio.mean()
    # A full opening requires both sustained spoke evidence and measured area.
    progress = np.maximum.accumulate(np.clip((aperture-.04)/.90,0.,1.))
    flow = sorted(i for i in verified if t[0]<i<t[-1])
    ordered = sorted((*t,*flow))
    correction = _interpolate(ordered,[verified.get(i,np.zeros(2)) for i in ordered],indices)
    fitted = limb(ends)
    fitted[:,1] += correction
    return dict(schema='octap.visible_limb_contour.v1',size=size,indices=indices,
                outline_uv=(limb(outlines)+correction[:,None])*ratio,axis_uv=fitted*ratio,
                wrist_uv=(limb(wrists)+correction)*ratio,flow_indices=np.asarray(flow,dtype=int),
                confidence=limb(scores),direct_observation=np.isin(indices,t),
                canopy_uv=full,canopy_open=np.interp(np.arange(count),ticks,progress),
                sampled_indices=ticks,canopy_area=area,spoke_sectors=spokes,
                shaft_indices=exposures,limb_indices=t,near_shaft=near,**extra)


def eligible(shot, job, block_model, detail_kind, focus, suppressed):
    # No cast replacement, no second subject and no inferred hand in an opted-out shot.
    return (block_model in ('REFERENCE','CLASSIC') and job.get('held_prop_mode','AUTO') in ('AUTO','OBSERVE')
            and not any(job.get('cast_signature') or ()) and not job.get('preserve_existing_cast')
            and not any(shot.get(k) for k in ('actors','hand_detail','detail_proxy','partials','footwear_detail',
                                               'vehicle_observations','body_recovery'))
            and detail_kind in (None,'hand','limbs') and (not suppressed or detail_kind in ('hand','limbs'))
            and not focus.get('suppressed_ids'))


def observe(video, count, fps, output, cancel, mode):
    """Cheap sparse gate before the denser pass. Never promote an isolated noun."""
    import cv2
    if __package__:
        from . import previs_footwear
    else:
        import previs_footwear
    if mode not in ('AUTO','OBSERVE') or not np.isfinite(fps) or fps<=0 or count<9 or count/fps>26:
        return None
    try:
        model = previs_footwear._model({'hand','arm','leg','foot','shoe','shoulder','head','umbrella'})
    except (ImportError,OSError,ValueError,RuntimeError,IndexError,KeyError,AttributeError):
        return None
    if model is None:
        return None
    cap = cv2.VideoCapture(str(video))
    try:
        size = tuple(round(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
        if min(size)<72:
            return None
        grid = tuple(np.rint(np.array(size)*min(1.,384/max(size))).astype(int))
        step = max(1.,fps/10,count/90)
        samples = np.unique(np.minimum(np.r_[np.rint(np.arange(0,count,step)).astype(int),count-1],count-1))
        probes = set(samples[np.rint(np.linspace(0,len(samples)-1,5)).astype(int)])
        records = {}
        ends = []
        for phase in (sorted(probes),sorted(set(samples)-probes)):
            current = None
            for i in phase:
                cancel()
                if current is None or i-current>12:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
                else:
                    for _ in range(i-current):
                        if not cap.grab():
                            return None
                current = i+1
                ok,image = cap.read()
                if not ok:
                    return None
                try:
                    if i==0 or i==count-1:
                        ends.append(cv2.cvtColor(cv2.resize(image,grid),cv2.COLOR_BGR2GRAY))
                    view = _view(model,image,grid,False)
                    if not any(k=='umbrella' and p>.1 for k,p,_ in view):
                        continue
                    pairs = _paired(view,_view(model,image,grid,True))
                    if pairs is None:
                        return None
                    gray = cv2.cvtColor(cv2.resize(image,grid),cv2.COLOR_BGR2GRAY)
                    row = _frame(int(i),gray,pairs)
                except (cv2.error,RuntimeError,ValueError,np.linalg.LinAlgError):
                    return None
                if row:
                    records[i] = row
            if not records and mode=='AUTO':
                return _observe_case(cap,ends,grid,size,samples,count,fps,output,cancel,previs_footwear)
            if len(records)<3 or not any(r['arms'] for r in records.values()):
                return None
    finally:
        cap.release()
    try:
        plan = _plan([records[i] for i in sorted(records)],count,fps,size)
    except (cv2.error,np.linalg.LinAlgError):
        return None
    if plan is None:
        return None
    np.savez_compressed(output,**plan,model_sha256=previs_footwear.MODEL_SHA)
    timing = _pusher_contact(plan,fps)
    return dict(kind='umbrella',mode=mode,method='paired_edge_limb_and_radial_opening',
                observations=str(output),samples=len(plan['sampled_indices']),
                open_frame=int(np.argmax(plan['canopy_open']>=.5)),
                near_shaft_samples=int(sum(plan['near_shaft'])),**timing)

def _limb_tracks(poses, boxes, size):
    """Require one common crop edge, distal joints and no independent head/body."""
    if (not poses or not boxes or any(not len(b) for b in boxes)
            or np.shape(size)!=(2,) or not np.isfinite(size).all() or min(size)<32):
        return False
    edges = np.ones(4, dtype=bool)
    for box in boxes:
        rect = np.asarray(box, dtype=float)
        if rect.ndim != 2 or rect.shape[1] != 4 or not np.isfinite(rect).all():
            return False
        if np.any(rect[:,2:]<=rect[:,:2]):
            return False
        scaled = rect / np.tile(size, 2)
        distance = np.c_[scaled[:, :2], 1-scaled[:, 2:]]
        edges &= (distance < .035).mean(axis=0) >= .85
    if not edges.any():
        return False
    for pose in poses:
        pose = np.asarray(pose)
        if pose.ndim!=3 or pose.shape[1:]!=(17,3) or not np.isfinite(pose).all():
            return False
        valid = pose[..., 2] >= .60
        # Even a single coherent face or torso is contrary evidence. Repeated
        # weak joint pairs should also protect a real person cropped at the edge.
        body = pose[...,2]>.42
        if ((valid[:,:5].sum(1)>=3).any() or (valid[:,[5,6,11,12]].sum(1)>=3).any()
                or (body[:,:7].sum(1)>=2).sum()>=3 or (body[:,11:].sum(1)>=3).sum()>=3):
            return False
        if (valid[:, :7].any(1).sum() >= 3 or valid[:, 11:13].any(1).sum() >= 3
                or valid[:, 15:].any(1).sum() >= 3 or valid[:, 9:11].any(1).sum() < 3):
            return False
    return True


def _pressing_wrist(poses, plan, source_size):
    """A single cropped arm follows the crossbar through a substantial stroke."""
    if len(poses)!=1 or plan.get('pressed_samples',0)<5:
        return None
    try:
        with np.load(plan['observations'],allow_pickle=False) as data:
            times = data['indices']
            size = data['size']
            palm = data['wrist_uv']
            bar = data['bar_y']
            press = data['pressing']
            case = data['case_uv']
            if (times.ndim!=1 or times.dtype.kind not in 'iu' or len(times)<5 or times[0]<0
                    or np.any(np.diff(times)!=1) or size.shape!=(2,) or np.any(size<=0)
                    or palm.shape!=(len(times),2) or press.shape!=times.shape or press.dtype.kind!='b'
                    or case.shape!=(5,) or case[2]<=0 or bar.shape!=(len(poses[0]),) or times[-1]>=len(bar)
                    or not all(np.isfinite(v).all() for v in (palm,case,size,bar))):
                return None
    except (OSError, ValueError, KeyError, IndexError, EOFError):
        return None
    width = case[2]
    wrists = poses[0][times,9:11]
    uv = wrists[:,:,:2]*(size/source_size)
    confident = wrists[:,:,2]>=.60
    # Two independently moving wrists or a second gesture are contrary evidence.
    if np.sum(confident.all(1)&(np.linalg.norm(uv[:,1]-uv[:,0],axis=1)>.20*width))>=3:
        return None
    nearby = np.linalg.norm(uv-palm[:,None],axis=2)<.25*width
    for side in (0,1):
        mask = press & confident[:,side]
        match = mask & nearby[:,side]
        if match.sum()<max(5,.8*mask.sum()):
            continue
        stroke = bar[times[match]]
        y = uv[match,side,1]
        travel = np.ptp(stroke)
        if (travel>.34*width and np.ptp(y)>.6*travel and np.std(y-stroke)<.13*width
                and np.corrcoef(y,stroke)[0,1]>.92):
            return [int(match.sum())]
    return None


def _matched_wrists(poses, plan, source_size):
    """Each rejected actor must independently reach this rod in its visible interval."""
    try:
        with np.load(plan['observations'],allow_pickle=False) as data:
            times = data['indices']
            size = data['size']
            rod = data['canopy_uv']
            if (times.ndim!=1 or times.dtype.kind not in 'iu' or len(times)<3 or times[0]<0
                    or np.any(np.diff(times)!=1) or size.shape!=(2,) or np.any(size<=0)
                    or rod.shape!=(len(poses[0]),5) or times[-1]>=len(rod) or not np.isfinite(rod).all()):
                return None
    except (OSError, ValueError, KeyError, IndexError, EOFError):
        return None
    start = rod[times,None,:2]
    line = rod[times,None,2:4]-start
    length = np.sum(line*line,axis=2)
    counts = []
    for pose in poses:
        if len(pose)!=len(rod):
            return None
        visible = pose[times,9:11,2]>=.60
        delta = pose[times,9:11,:2]*(size/source_size)-start
        t = np.sum(delta*line,axis=2)/np.maximum(1.,length)
        distance = np.linalg.norm(delta-line*t.clip(0,1)[...,None],axis=2)
        n = int(np.any(visible & (distance<.11*min(size)),axis=1).sum())
        if n<3:
            return None
        counts.append(n)
    return counts


def review_edge_tracks(data, cancel):
    """Reject the full-body interpretation only after an independent local solve."""
    import json
    from pathlib import Path
    if __package__:
        from .previs_source_joints import observations
    else:
        from previs_source_joints import observations
    if (data.get('motion_profile','SIMPLIFIED')!='SIMPLIFIED' or data.get('block_model','REFERENCE')!='REFERENCE'
            or data.get('held_prop_mode','AUTO')!='AUTO' or data.get('people_focus','ALL')!='ALL'
            or any(data.get('cast_signature') or ()) or data.get('preserve_existing_cast')):
        return
    for shot in data['shots']:
        cast = shot.get('actors', ())
        if (not 1 <= len(cast) <= 2 or not shot.get('camera') or
                any(shot.get(k) for k in ('contact_groups','detail_view','detail_proxy','hand_detail',
                                         'body_recovery','footwear_detail','partials',
                                         'cropped_walk','verified_exit_framing')) or
                any(a.get('schematic') or a.get('short_face') or a.get('support') or a.get('role_type')
                    or not a.get('source_person_ids') for a in cast)):
            continue
        folder = Path(shot['camera']).parent.parent
        try:
            people = json.loads((folder/'people.json').read_text('utf-8-sig'))
            ids = {str(i) for a in cast for i in a['source_person_ids']}
            if {str(t['id']) for t in people['tracks']} != ids:
                continue
            boxes = []
            for track in people['tracks']:
                for run in track['runs']:
                    boxes.append(np.asarray(run['boxes'])[np.asarray(run['observed'], dtype=bool)])
            size = (people['width'], people['height'])
            if min(size) < 32 or len(boxes) < len(ids):
                continue
            measured = [observations(shot, a, (data['width'],data['height']), data['fps']) for a in cast]
            vehicle = bool(shot.get('vehicle_observations'))
            fragment = not vehicle and not _limb_tracks(measured, boxes, size)
        except (OSError, KeyError, ValueError, IndexError, TypeError):
            continue
        cancel()
        output = Path(shot['camera']).parent/'edge-limb.npz'
        if fragment:
            if __package__:
                from . import previs_sheet_insert
            else:
                import previs_sheet_insert
            plan = previs_sheet_insert.observe(shot,people,measured,data['fps'],folder,output,cancel)
        elif vehicle:
            if __package__:
                from . import previs_detail_vehicle
            else:
                import previs_detail_vehicle
            plan = previs_detail_vehicle.observe(shot,measured,(data['width'],data['height']),boxes,size,
                                                  folder/'input.mp4',data['fps'],output,cancel)
        else:
            plan = observe(folder/'input.mp4', shot['end']-shot['first'], data['fps'],output,cancel,'AUTO')
        if fragment and plan and plan.get('kind')=='sheet':
            matches = []
        elif vehicle and plan and plan.get('kind')=='vehicle_door':
            matches = [plan['wrist_frames'] if i==plan['arm_index'] else 0 for i in range(len(cast))]
        elif plan and plan.get('kind')=='luggage':
            matches = _pressing_wrist(measured,plan,(data['width'],data['height']))
        elif plan and plan.get('kind')=='umbrella' and plan.get('near_shaft_samples',0)>=3:
            matches = _matched_wrists(measured,plan,(data['width'],data['height']))
        else:
            continue
        if matches is None:
            continue
        shot['rejected_body_tracks'] = dict(reason='edge_limb_without_torso', source_ids=sorted(ids),
                                             matching_wrist_frames=matches,
                                             alternatives=[dict(id=a['id'],data=a['data']) for a in cast])
        if fragment:
            shot['rejected_body_tracks'].update(reason='confirmed_hand_in_short_body_box',
                                                matching_hand_samples=plan['fragment_samples'])
        if vehicle:
            # Retain every input for review, but do not superimpose the
            # uncropped whole-vehicle proxy on the measured near side.
            shot['rejected_body_tracks'].update(reason='vehicle_panel_reflection_and_arm',
                vehicle_observations=shot['vehicle_observations'],vehicle_view=shot['vehicle_view'])
            shot['vehicle_observations'] = []
            shot['vehicle_view'] = dict(shot['vehicle_view'],door='closing')
        shot.update(actors=[], detail_kind='hand', hand_detail=dict(observations=plan['observations'],
                    identity_source='unknown',prop_insert=plan))
        note = ('仅恢复连续可见的前臂与片材轮廓，离画、握持及身份待确认' if fragment else
                '仅恢复持续可见的前臂与道具，画外身份未确认')
        shot.setdefault('limitations',[]).append(note)


def _placement(row, size, slopes, rod, radius, apparent_radius, wrist, depth):
    """Back-project the two observed rod ends. The wrist fixes monocular scale."""
    left,bottom = slopes.min(0)
    right,top = slopes.max(0)
    unit = np.array([right-left,bottom-top])/size
    hub,grip = row[:4].reshape(2,2)
    a = np.r_[[left,top]+unit*grip,-1.]
    b = np.r_[[left,top]+unit*hub,-1.]
    # The grip is nearer than the hub when looking into the lining.
    length = max(np.linalg.norm(b-a)*1.02,apparent_radius*abs(unit[0])*rod/radius)
    ratio = np.clip((a@b-np.sqrt(max(0.,(a@b)**2-(a@a)*(b@b-length**2))))/(a@a),.45,1.)
    shaft = grip-hub
    t = np.clip((wrist-hub)@shaft / max(1.,shaft@shaft),0.,1.)
    hub_z = depth*(1.-t+t/ratio)
    root = hub_z*ratio*a
    delta = hub_z*b-root
    return root,delta/np.linalg.norm(delta),np.linalg.norm(delta)/rod


def _stroke(rows, progress, indices, ends):
    """Measure the sliding sleeve along the rod and stop driving it upon release."""
    a = rows[indices,:2]
    line = rows[indices,2:4]-a
    u = np.sum((ends-a)*line,axis=1)/np.maximum(1.,np.sum(line*line,axis=1))
    radius = max(1,len(indices)//38)
    u = np.array([np.median(u[max(0,i-radius):i+radius+1]) for i in range(len(u))])
    phase = progress[indices]
    reached = np.minimum.accumulate(u)
    released = np.maximum.accumulate(np.where(phase>.85,np.clip((u-reached-.045)/.12,0.,1.),0.))
    sleeve = np.where(phase>.85,reached,u)
    return np.clip(u,.04,.97),np.clip(sleeve,.08,.85),released


def _pusher_contact(plan,fps):
    """Report observed runner contact, never the withdrawn hand or the support grip."""
    indices = np.asarray(plan['indices'])
    direct = np.asarray(plan['limb_indices'])[np.asarray(plan['near_shaft'],dtype=bool)]
    rows = plan['canopy_uv']
    phase = plan['canopy_open']
    tip,runner,release = _stroke(rows,phase,indices,plan['axis_uv'][:,1])
    active = np.isin(indices,direct) & (release<=0.) & (np.abs(tip-runner)<.04)
    anchors = indices[active]
    if (len(anchors)<6 or np.max(np.diff(anchors))>.24*fps
            or phase[anchors[0]]>.2 or phase[anchors[-1]]<.8
            or np.ptp(runner[active])<.15):
        return {}
    return dict(contact_range=[int(anchors[0]),int(anchors[-1])],contact_part='runner')


def track_canopy(data):
    rows = data['canopy_uv']
    progress = data['canopy_open']
    indices = data['indices']
    length = np.linalg.norm(rows[:,:2]-rows[:,2:4],axis=1)
    fraction = rows[:,4]/np.maximum(length,1.)
    opened = np.median(fraction[progress>.9])
    end,runner,release = _stroke(rows,progress,indices,data['axis_uv'][:,1])
    return dict(rows=rows,progress=progress,opened=opened,tip=data['axis_uv'][:,1],
                apparent=(1.-progress)*length*opened+progress*rows[:,4],
                runner=np.interp(np.arange(len(rows)),indices,runner),
                end=end,release=release)


def _pole(track, time, size, slopes, rod, radius):
    # Monocular scale is ambiguous. Keep one physical length for the whole
    # cut and solve the two camera depths, never scale the prop to the wrist.
    row = track['rows'][time]
    point,direction,scale = _placement(row,size,slopes,rod,radius,track['apparent'][time],row[:2],1.)
    point = point/scale
    hub = point+rod*direction
    ratio = point[2]/hub[2]
    return point,direction,ratio


def _on_shaft(t, ratio):
    # Perspective-correct position along the rod, measured from the crown.
    return t/(ratio+t*(1.-ratio))


def block_contact(track, i, time, size, slopes, along, section, forward):
    """Place the existing terminal face tangent to the shaft in camera space."""
    from .previs_detail_hand import _axes, _unit
    from .previs_prop_mesh import HUB_Z, RADIUS
    point,direction,ratio = _pole(track,time,size,slopes,HUB_Z,RADIUS)
    t = _on_shaft(track['end'][i],ratio)
    target = point+HUB_Z*(1.-t)*direction
    axis = _unit([along[0],-along[1],-.16])
    transverse = _unit(np.cross(axis,direction))
    normal = _unit(axis-(axis@direction)*direction)
    # Use the actual cap and side of the native rectangular lower-arm shell.
    ends = section@forward
    terminal = ends>np.median(ends)
    distal = section[terminal].mean(0)
    longitudinal = _unit(distal-section[~terminal].mean(0))
    across = np.linalg.svd(section[terminal]-distal,full_matrices=False)[2][0]
    if across[np.argmax(abs(across))]<0:
        across = -across
    rotation = _axes(axis,transverse)@_axes(longitudinal,across).T
    relative = (section-distal)@rotation.T
    width = np.ptp(relative@transverse)
    release = track['release'][i]
    # The end rests at the narrow lower edge of the stock sliding sleeve.
    clearance = .0156+release*.48*width
    cap = target-normal*(clearance+np.max(relative@normal))
    if release>0.:
        # Once the runner stays up, follow the measured withdrawing tip.
        # Stay on the original side of the shaft's tangent plane.
        left,bottom = slopes.min(0)
        right,top = slopes.max(0)
        ray = np.r_[[left,top]+track['tip'][i]*[right-left,bottom-top]/size,-1.]
        if abs(ray@normal)>.05:
            depth = (cap@normal)/(ray@normal)
            if .60*-cap[2]<depth<1.45*-cap[2]:
                cap += release*(ray*depth-cap)
    wrist = cap-rotation@distal
    return wrist/-wrist[2],-wrist[2],rotation


def _shoulders(elbow, other, span, lengths, outward):
    """Intersect upper-arm spheres after translating by the fixed shoulder span."""
    delta = other-span-elbow
    distance = np.linalg.norm(delta)
    a,b = lengths
    if distance<=abs(a-b)+1e-6 or distance>=a+b:
        return None
    axis = delta/distance
    center = (a*a-b*b+distance*distance)/(2*distance)
    reach = outward-axis*(axis@outward)
    if np.linalg.norm(reach)<1e-6:
        return None
    return elbow+center*axis+np.sqrt(max(0.,a*a-center*center))*reach/np.linalg.norm(reach)


def _paired_shoulders(rest, vertices, weights, side, target, other, active, holding, slopes, outward):
    """Solve the unobserved shoulder line from both measured forearms."""
    from .previs_detail_hand import _axes, _unit

    elbows = (other,target) if side else (target,other)
    forearms = (holding,active) if side else (active,holding)
    shoulder_span = rest[16]-rest[17]
    chord = elbows[0]-elbows[1]
    if not (np.linalg.norm(chord)>np.linalg.norm(shoulder_span)+.01 and abs(outward[0])>.8):
        return
    across = _unit(chord)
    view = np.array([np.sign(outward[0]),0.,.75])
    backward = view-(view@across)*across
    if np.linalg.norm(backward)<.35:
        return
    back = _unit(backward)
    up = np.cross(across,back)
    body = _axes(across,up)@_axes(shoulder_span,rest[12]-rest[0]).T
    span = body@shoulder_span
    length = np.linalg.norm(rest[18:20]-rest[16:18],axis=1)
    center = _shoulders(elbows[1],elbows[0],span,length[::-1],back)
    if center is None:
        return
    root = center-body@(rest[17]-rest[0])
    # Keep inferred anatomy outside the frame. Neither elbow, camera nor
    # the measured wrist path gets moved to hide the rest of the character.
    groups = weights.argmax(1)
    shell = vertices[(groups<16)]
    hidden = (shell-rest[0])@body.T+root
    if not np.isfinite(hidden).all() or np.any(hidden[:,0]*np.sign(outward[0]) < -hidden[:,2]*np.max(abs(slopes[:,0]))):
        return
    upper = []
    for i in (0,1):
        delta = rest[18+i]-rest[16+i]
        lower = forearms[i]@(rest[20+i]-rest[18+i])
        arm = elbows[i]-center-(span if i==0 else 0.)
        if abs(_unit(arm)@_unit(lower))>.92:
            return
        rotation = _axes(arm,lower)@_axes(delta,np.array([0.,0.,1.])).T
        # The distal block and forearm must stay in front of the torso.
        for joint,basis,pivot in ((16+i,rotation,elbows[i]-arm),(18+i,forearms[i],elbows[i])):
            local = vertices[groups==joint]-rest[joint]
            if joint<18:
                local = local[local@_unit(delta)>.12]
            world = local@basis.T+pivot
            if not len(local) or np.min((world-root)@body[:,2]+rest[0,2])<np.max(shell[:,2])+.005:
                return
        upper.append(rotation)
    return body,root,upper


def holding_pose(scene, cam, data, track, start, rest, vertices, weights, side, rays):
    """Solve two observed endpoints on a single unmodified reference skeleton."""
    args = scene,cam,data,track,start,rest,vertices,weights,side,rays
    # Use the paired shot only for the native block with corroborated
    # sleeve and base contacts. Reject a whole trial rather than mix poses.
    if ('grip_indices' in data and 'near_shaft' in data and 'canopy_uv' in data
            and np.count_nonzero(data['near_shaft'])>=6 and weights.shape[1]==24
            and np.all((weights[:,16:20]>.55).sum(0)==8)):
        result = _holding_pose(*args,paired=True)
        if result is not None:
            return result
    return _holding_pose(*args,paired=False)


def _holding_pose(scene, cam, data, track, start, rest, vertices, weights, side, rays, *, paired):
    from .previs_detail_hand import _align, _axes, _unit
    from .previs_prop_mesh import HUB_Z, RADIUS
    times = data['grip_indices']
    t = data['grip_t']
    fps = float(data['grip_fps'])
    indices = data['indices']
    size = data['size']
    count = len(track['rows'])
    if (len(times)<5 or t.shape!=times.shape or np.any(np.diff(times)<=0) or
            times[0]<0 or times[-1]>=count or not np.isfinite(t).all() or not 0.<fps<1000):
        return None
    first,last = indices[[0,-1]]
    shoulder,elbow = 16+side,18+side
    second,forearm = 17-side,19-side
    lengths = [np.linalg.norm(rest[j+2]-rest[j]) for j in (shoulder,second)]
    blocks = []
    for bone in (elbow,forearm):
        section = vertices[weights[:,bone]>.55]-rest[bone]
        if len(section)!=8:
            return None
        forward = rest[bone+2]-rest[bone]
        cap = section@forward>np.median(section@forward)
        distal = section[cap].mean(0)
        length = distal-section[~cap].mean(0)
        across = np.linalg.svd(section[cap]-distal,full_matrices=False)[2][0]
        blocks.append((distal,_axes(length,across),section-distal))
    ticks = np.arange(count)
    grip = np.interp(ticks,times,t)
    distance = np.min(abs(ticks[:,None]-times),axis=1)/fps
    fade = np.clip((distance-.16)/.14,0.,1.)
    # A measured handle near the boundary disappearing for several samples
    # is a crop. Fade toward the exterior promptly, never detach the grip.
    stride = float(np.median(np.diff(times)))
    entry = .20*fps
    if paired and .04*fps<=stride<=.16*fps:
        if (first>=3*stride and times[0]<=stride and np.sum(times<first)>=3
                and np.min(np.minimum(data['axis_uv'][0,0],size-data['axis_uv'][0,0])/size)<.035):
            entry = min(3.*stride,first)
        for lo,hi in zip(times[:-1],times[1:]):
            if hi-lo>.6*fps:
                edge = track['rows'][[lo,hi],2:4]/size
                if np.all(np.min(np.minimum(edge,1.-edge),axis=1)<.04):
                    ramp = np.clip(distance[lo:hi+1]*fps/(1.45*stride),0.,1.)
                    fade[lo:hi+1] = ramp*ramp*(3.-2.*ramp)
    tail = data.get('exit_indices')
    tips = None
    if tail is not None and track['release'][-1]>.95:
        tips = _interpolate(tail,data['exit_uv'],ticks)
    points = data['axis_uv']
    along = np.median(points[:,1]-points[:,0],axis=0)
    outward = _unit([-along[0],along[1],0.])
    body_basis = _axes(rest[16]-rest[17],rest[12]-rest[0])
    lateral = np.array([np.sign(outward[0]),0.,0.])
    if not lateral[0]:
        return None
    up = np.array([0.,1.,0.])
    left = _unit(lateral-np.array([0.,0.,1.]))*(1 if side==0 else -1)
    body = _axes(left,up+.22*lateral+np.array([0.,0.,.22]))@body_basis.T
    span = body@(rest[second]-rest[shoulder])
    poses = np.empty((count,24,3,3))
    roots = np.empty((count,3))
    for i in ticks:
        scene.frame_set(int(start+i))
        world = np.asarray(cam.matrix_world)
        rotation = world[:3,:3]
        corners = np.asarray(cam.data.view_frame(scene=scene))
        slopes = corners[:,:2]/-corners[:,2,None]
        point,shaft,ratio = _pole(track,i,size,slopes,HUB_Z,RADIUS)
        # Keep the small observed cap tangent to the real straight handle.
        # Shift the contact inward when the distal face is clipped by
        # the frame boundary, keeping its center on the visible grip.
        clearance = np.clip((.55-track['runner'][i])/.25,0.,1.)
        offset = np.clip(HUB_Z*(1.-_on_shaft(grip[i],ratio))+.025*clearance,-.06,.045)
        anchor = point+shaft*(offset-.13*fade[i])
        # The lower elbow can open out as the pusher clears the handle.
        edge = _unit(np.array([(.10+.48*clearance+.25*fade[i])*np.sign(outward[0]),np.sign(point[1]),0.]))
        reach = _unit(edge-shaft*(edge@shaft))
        if np.linalg.norm(reach)<.99:
            return None
        holding = _axes(-reach,shaft)@blocks[1][1].T
        profile = blocks[1][2]@holding.T
        other = anchor+reach*(.0156-np.min(profile@reach))-holding@blocks[1][0]
        j = np.clip(i,first,last)-first
        observed,ray,depth,active = rays[j]
        active = observed[:3,:3].T@active
        target = ray*depth-active@(rest[elbow+2]-rest[elbow])
        if tips is not None and i>=tail[0]:
            left,bottom = slopes.min(0)
            right,top = slopes.max(0)
            aim = np.r_[[left,top]+tips[i]*[right-left,bottom-top]/size,-1.]
            cap = target+active@blocks[0][0]
            target += aim*(-cap[2])-cap
        elif i<first or i>last:
            target += outward*.17*min(1.,abs(i-np.clip(i,first,last))/(entry if i<first else .20*fps))
        if paired:
            trial = _paired_shoulders(rest,vertices,weights,side,target,other,active,holding,slopes,outward)
            if trial is None:
                return
            basis,base,arms = trial
            poses[i] = rotation@basis
            poses[i,16:18] = rotation@arms
            for joint,lower in ((elbow,active),(forearm,holding)):
                poses[i,joint] = poses[i,joint+2] = poses[i,joint+4] = rotation@lower
            roots[i] = world[:3,3]+rotation@base
            continue
        # The shoulder line is unobserved. Select a forward reaching
        # orientation that satisfies both anatomical upper-arm lengths.
        edge_ray = max(abs(slopes[:,0]))
        center = _shoulders(target,other,span,lengths,lateral+np.array([0.,0.,edge_ray]))
        if center is None:
            return None
        poses[i] = rotation@body
        for joint,direction,lower in ((shoulder,target-center,active),(second,other-center-span,holding)):
            poses[i,joint] = rotation@_align(body@(rest[joint+2]-rest[joint]),direction,up)@body
            poses[i,joint+2] = poses[i,joint+4] = poses[i,joint+6] = rotation@lower
        roots[i] = world[:3,3]+rotation@(center-body@(rest[shoulder]-rest[0]))
    if paired and count>1:
        axes = poses[:,[0,16,17]]
        angle = .5*(np.sum(axes[1:]*axes[:-1],axis=(-2,-1))-1.)
        if not np.isfinite(angle).all() or np.min(angle)<np.cos(np.deg2rad(min(20.,480./fps))):
            return
    return poses,roots,ticks+start


def _fold(part, vertices, ratio, hub, span=None):
    """Contract the stock canopy about its crown, keeping radial ribs at length."""
    result = vertices.copy()
    distance = np.linalg.norm(vertices[:,:2],axis=1)
    if part in {'布面','拼缝包边','弧形主骨','接头及伞珠','斜撑'}:
        result[:,:2] *= ratio
        extension = np.sqrt((hub-vertices[:,2])**2+(1.-ratio**2)*distance**2)
        if span is not None:
            # The outer folding section retracts as the crown closes. Keep
            # a continuous tapered hem clear of the sliding sleeve.
            extension *= span
        result[:,2] = hub-extension
    return result


def add_canopy(context, cam, shot, data, track):
    """Key the standard editable umbrella separately from the arm's shorter visibility."""
    from mathutils import Vector
    from . import previs_prop_mesh as mesh
    from .previs_scene import _visibility

    rows = data['canopy_uv']
    progress = data['canopy_open']
    size = data['size']
    count = shot['end']-shot['first']
    if (rows.shape!=(count,5) or progress.shape!=(count,) or not np.isfinite(rows).all()
            or not np.isfinite(progress).all() or not np.any(progress>.9) or not np.any(progress<.1)
            or (np.linalg.norm(rows[:,:2]-rows[:,2:4],axis=1)<2).any()):
        raise ValueError('伞面或主轴观测无效')
    first = shot['first']+1
    scene = context.scene
    root = mesh.create(scene.collection, f"镜头 {shot['id']} · 开伞",dict(kind='umbrella',variant='folding'))
    root.rotation_mode = 'QUATERNION'
    fraction = rows[:,4]/np.linalg.norm(rows[:,:2]-rows[:,2:4],axis=1)
    closed = np.clip(.87*np.median(fraction[progress<.1])/track['opened'],.08,.48)
    keys,runner_keys = [],[]
    for obj in root.children:
        part = obj.get('octap_prop_part')
        coords = np.array([vertex.co[:] for vertex in obj.data.vertices])
        folded = _fold(part,coords,closed,mesh.HUB_Z,span=.87)
        slider = part in {'伞帽与滑套','饰环','斜撑'}
        if np.array_equal(coords,folded) and not slider:
            continue
        obj.shape_key_add(name='展开',from_mix=False)
        if not np.array_equal(coords,folded):
            key = obj.shape_key_add(name='收拢',from_mix=False)
            key.data.foreach_set('co',np.float32(folded).ravel())
            keys.append(key)
        if slider:
            sleeve = (coords[:,2]>.50)&(coords[:,2]<mesh.HUB_Z-.055)&(np.linalg.norm(coords[:,:2],axis=1)<.03)
            coords[sleeve,2] -= .52
            key = obj.shape_key_add(name='推伞',from_mix=False)
            key.data.foreach_set('co',np.float32(coords).ravel())
            runner_keys.append(key)
    previous = None
    prior = scene.frame_current
    try:
        for i,(row,amount) in enumerate(zip(rows,progress)):
            frame = i+first
            scene.frame_set(frame)
            corners = np.array(cam.data.view_frame(scene=scene))
            slopes = corners[:,:2]/-corners[:,2,None]
            point,direction,ratio = _pole(track,i,size,slopes,mesh.HUB_Z,mesh.RADIUS)
            offset = .614-mesh.HUB_Z*(1.-_on_shaft(track['runner'][i],ratio))
            for key in runner_keys:
                key.value = float(np.clip(offset/.52,0.,1.))
                key.keyframe_insert('value',frame=frame)
            root.location = cam.matrix_world @ Vector(point)
            rotation = cam.matrix_world.to_quaternion() @ Vector(direction).to_track_quat('Z','Y')
            if previous is not None and previous.dot(rotation)<0.:
                rotation.negate()
            root.rotation_quaternion = previous = rotation
            for field in ('location','rotation_quaternion'):
                root.keyframe_insert(field,frame=frame)
            if i in (0,count-1) or amount!=progress[i-1] or amount!=progress[i+1]:
                for key in keys:
                    key.value = float(1.-amount)
                    key.keyframe_insert('value',frame=frame)
        _visibility([root,*root.children],first,first+count)
    finally:
        scene.frame_set(prior)


def _case_rails(first, last):
    """Find two long parallel posts that retract above a stationary dark case."""
    import cv2
    h,w = first.shape
    candidates = cv2.connectedComponentsWithStats(((first<70)&(last<70)).astype('uint8'))[2][1:]
    for x,y,width,height,area in candidates:
        if not (.18*w<width<.72*w and y>.38*h and y+height>=.96*h
                and area>.48*width*height and x>0 and x+width<w):
            continue
        # Paired column contrasts and independent late disappearance.
        r = max(3,round(.06*width))
        image = cv2.blur(first.astype('float32'),(3,3))[:y]
        core = image[:,r:-r]
        contrast = np.minimum(image[:,:-2*r],image[:,2*r:])-core
        valid = (contrast>20)&(last[:y,r:-r].astype(float)-core>18)
        scores = valid.sum(0)
        center = x+width*.5-r
        columns = np.arange(len(scores))
        peaks = [np.argmax(scores*((columns-center)*sign>.08*width)*((columns-center)*sign<.38*width)) for sign in (-1,1)]
        a,b = np.array(peaks)+r
        if not .20*width<b-a<.62*width or abs(.5*(a+b)-x-.5*width)>.09*width:
            continue
        if (valid[:,peaks].all(1)).sum()<.45*width:
            continue
        return np.array([x,y,width,a,b],float)


def _case_height(gray, geometry):
    x,seat,width,a,b = np.rint(geometry).astype(int)
    band = gray[:seat,a:b+1]
    black = (band<64).mean(1)
    rows = np.flatnonzero(black>.70)
    if not len(rows):
        return None
    groups = np.split(rows,np.flatnonzero(np.diff(rows)>2)+1)
    groups = [g for g in groups if .023*width<=len(g)<.145*width]
    return np.median(groups[0]) if groups else None


def _case_masks(views):
    if any(k in {'leg','shoe','foot','head','shoulder'} and score>.23 and m.mean()>.01
           for view in views for k,score,m in view):
        return None
    pairs = {}
    for label,score,mask in views[0]:
        for k,p,n in views[1]:
            if label!=k or k not in ('hand','arm','sleeve','luggage'):
                continue
            shared = mask & n
            agreement = shared.sum()/max(1,(mask|n).sum())
            confidence = np.sqrt(score*p)*agreement
            if agreement<.60 or confidence<(.32 if k=='luggage' else .025):
                continue
            if k not in pairs or confidence>pairs[k][0]:
                pairs[k]=(confidence,shared)
    return pairs


def _case_sample(geometry, views, gray):
    """Confirm the same stationary container and measure palm and sleeve separately."""
    import cv2
    pairs = _case_masks(views)
    if pairs is None:
        return None
    x,y,width,a,b = geometry
    luggage = pairs.get('luggage')
    if luggage is None:
        return {}
    cloud = np.column_stack(np.where(luggage[1])[::-1])
    if (np.max(abs(np.array([cloud[:,0].min()-x,cloud[:,0].max()-x-width])))>.10*width
            or cloud[:,1].max()<.96*gray.shape[0]):
        return {}
    height = _case_height(gray,geometry)
    row = dict(height=height)
    if 'hand' not in pairs:
        return row
    confidence,mask = pairs['hand']
    palm = np.column_stack(np.where(mask)[::-1])
    if len(palm)<.012*width**2:
        return row
    tip = np.median(palm[palm[:,1]>=np.quantile(palm[:,1],.92)],axis=0)
    pressed = (height is not None and abs(height-tip[1])<.11*width and a<=tip[0]<=b)
    center = np.median(palm,axis=0)
    # A cuff can leave the frame before the hand. Require a continuous
    # connection back to an edge, or a small independent fingertip crop.
    region = mask.copy()
    for label in ('sleeve','arm'):
        if label in pairs:
            sleeve = pairs[label][1]
            reach = max(3,int(.10*width))
            if (cv2.dilate(mask,np.ones((reach,reach),'uint8'))&sleeve).any():
                region |= sleeve
    points = np.column_stack(np.where(region)[::-1])
    border = np.min(np.c_[points,np.array(gray.shape[::-1])-1-points],axis=1)
    base = points[border<.045*width]
    if len(base)<4:
        return row
    entry = np.median(base,axis=0)
    if np.linalg.norm(tip-entry)<.075*width:
        return row
    outline = cv2.convexHull(points.astype('int32'))[:,0]
    if len(outline)<6:
        return row
    row.update(confidence=confidence,pressed=pressed,tip=tip,entry=entry,center=center,
               outline=outline[np.arange(48)*len(outline)//48])
    return row


def _case_solve(records, geometry, grid, size, count, fps):
    """Accept a long observed stroke, with the palm on the bar as it descends."""
    x,y,width,a,b = geometry
    ticks = sorted(records)
    valid = [i for i in ticks if records[i]]
    heights = [i for i in valid if records[i]['height'] is not None]
    palms = [i for i in valid if 'tip' in records[i]]
    press = [i for i in palms if records[i]['pressed']]
    if (len(valid)<.7*len(ticks) or len(press)<5 or len(heights)<7 or len(palms)<6
            or heights[0]>.20*fps or valid[-1]<count-1-.20*fps
            or max(np.diff(heights))>.36*fps or max(np.diff(palms))>.32*fps or max(np.diff(press))>.32*fps
            or heights[-1]>count-1-.25*fps):
        return None
    line = np.array([records[i]['height'] for i in heights])
    moving = [i for i in press if records[i]['height']>line[0]+.10*width]
    if (len(moving)<3 or line[-1]<y-.22*width or line[-1]-line[0]<.5*width
            or np.max(np.maximum.accumulate(line)-line)>.06*width
            or np.ptp([records[i]['height'] for i in press])<.46*width
            or np.max(np.diff(line))>.26*width or palms[0]>moving[0]-.15*fps):
        return None
    # The bar should disappear at the measured seat. Across visible frames
    # the total travel cannot reverse merely because the hand retracts.
    ratio = np.array(size)/grid
    stroke = np.interp(np.arange(count),heights+[heights[-1]+.10*fps],
                       [*np.maximum.accumulate(line),y+.03*width])
    indices = np.arange(palms[0],palms[-1]+1)
    def interp(field):
        values = np.array([records[i][field] for i in palms])
        out = [np.interp(indices,palms,v) for v in values.reshape(len(values),-1).T]
        return np.stack(out,axis=1).reshape(len(indices),*values.shape[1:])
    endpoints = np.stack([interp('entry'),interp('tip')],axis=1)
    delta = endpoints[:,1]-endpoints[:,0]
    if (np.min(np.linalg.norm(delta,axis=1))<2 or np.median(abs(delta[:,0]))<.08*width
            or np.median(delta[:,1])<.12*width):
        return None
    hold = (indices>=press[0])&(indices<=press[-1])
    return dict(schema='octap.visible_limb_contour.v1',size=size,indices=indices,
                outline_uv=interp('outline')*ratio,axis_uv=endpoints*ratio,
                wrist_uv=interp('center')*ratio,confidence=interp('confidence'),
                case_uv=geometry*ratio[[0,1,0,0,0]],bar_y=stroke*ratio[1],
                pressing=hold,contact_indices=press,palm_indices=palms,bar_indices=heights)


def _observe_case(cap, ends, grid, size, samples, count, fps, output, cancel, model_source):
    import cv2
    if len(ends)!=2 or min(size)<96:
        return None
    first,last = ends
    geometry = _case_rails(first,last)
    if geometry is None or _case_height(first,geometry) is None or _case_height(last,geometry) is not None:
        return None
    labels = {'hand','arm','leg','foot','shoe','shoulder','head','luggage','sleeve','box'}
    try:
        model = model_source._model(labels)
    except (ImportError,OSError,ValueError,RuntimeError,IndexError,KeyError,AttributeError):
        return None
    if model is None:
        return None
    records = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    current = 0
    for i in samples:
        cancel()
        for _ in range(i-current):
            if not cap.grab():
                return None
        current = i+1
        ok,frame = cap.read()
        if not ok:
            return None
        try:
            views = [_view(model,frame,grid,flip) for flip in (False,True)]
            gray = cv2.cvtColor(cv2.resize(frame,grid),cv2.COLOR_BGR2GRAY)
            sample = _case_sample(geometry,views,gray)
        except (cv2.error,RuntimeError,ValueError):
            return None
        if sample is None or (len(records)<3 and not sample):
            return None
        records[int(i)] = sample
    plan = _case_solve(records,geometry,grid,size,count,fps)
    if plan is None:
        return None
    if __package__:
        from . import previs_insert_exit
    else:
        import previs_insert_exit
    previs_insert_exit.observe(plan,cap,grid,count,fps,cancel)
    np.savez_compressed(output,**plan,model_sha256=model_source.MODEL_SHA)
    return dict(kind='luggage',mode='AUTO',method='paired_palm_and_retracting_rails',
                observations=str(output),samples=len(plan['bar_indices']),
                pressed_samples=len(plan['contact_indices']),
                contact_range=[int(plan['contact_indices'][0]),int(plan['contact_indices'][-1])])


def _case_frame(case, size, slopes):
    # Measure the relative handle travel in units of a compact carry-on.
    left,bottom = slopes.min(0)
    right,top = slopes.max(0)
    x,seat,width,a,b = case
    scale = .30/width
    depth = scale*size[0]/(right-left)
    origin = np.array([left+(x+.5*width)*(right-left)/size[0],top-seat*(top-bottom)/size[1],-1.])*depth
    return origin,scale


def track_case(data):
    ends = data['axis_uv']
    delta = ends[:,1]-ends[:,0]
    width = data['case_uv'][2]
    reliable = np.flatnonzero(np.linalg.norm(delta,axis=1)>.46*width)
    if len(reliable):
        delta[:reliable[0]] = delta[reliable[0]]
    return dict(case=data['case_uv'],bar=data['bar_y'],press=data['pressing'],ends=ends,delta=delta)


def case_contact(track, i, time, size, slopes, along, section, forward):
    """Use the stock forearm's lowest corner against the observed crossbar."""
    from .previs_detail_hand import _axes, _unit
    origin,scale = _case_frame(track['case'],size,slopes)
    x,y,w,a,b = track['case']
    axis = np.median(track['delta'][max(0,i-5):i+6],axis=0)
    along = _unit(axis)
    cap = section@forward>np.median(section@forward)
    end = section[cap].mean(0)
    across = np.linalg.svd(section[cap]-end,full_matrices=False)[2][0]
    basis = _axes(end-section[~cap].mean(0),across)
    rotation = _axes(_unit([along[0],-along[1],-.26]),np.array([along[1],along[0],0.]))@basis.T
    relative = (section-end)@rotation.T
    tip = track['ends'][i,1]
    target = origin+scale*np.array([tip[0]-x-.5*w,y-tip[1],0.])
    bar = origin[1]+scale*(y-track['bar'][time])
    if track['press'][i]:
        target[1] = bar+.011
    elif a-.1*w<tip[0]<b+.1*w:
        target[1] = max(target[1],bar+.011)
    bottom = relative[relative[:,1]<relative[:,1].min()+.002].mean(0)
    target[1] -= relative[:,1].min()
    target[0] -= bottom[0]
    target[2] -= bottom[2]
    wrist = target-rotation@end
    return wrist/-wrist[2],-wrist[2],rotation


def add_case(context,cam,shot,data,track):
    """Key a separate case, crossbar and nested tubes in the shot's camera frame."""
    from mathutils import Vector
    from . import previs_prop_mesh as mesh
    from .previs_scene import _visibility
    scene = context.scene
    collection = scene.collection
    root = mesh._root(collection,f"镜头 {shot['id']} · 行李箱")
    root.rotation_mode = 'QUATERNION'
    x,y,width,a,b = track['case']
    scale = .30/width
    metal = mesh._material('Telescopic','939BA4',.4,.32)
    shell = mesh._material('Case','555C68')
    grip = mesh._material('Grip','343941')
    mesh._box(collection,root,'箱体',shell,(.30,.42,.17),(0.,-.21,-.085),.024)
    center = (.5*(a+b)-x-.5*width)*scale
    bar = mesh._box(collection,root,'拉杆握把',grip,((b-a)*scale+.024,.020,.025),bevel=.005)
    tubes = []
    for side,px in zip(('左','右'),(a,b)):
        tube_x = (px-x-.5*width)*scale
        for label,radius in [('外管',.015),('内管',.011)]:
            obj = mesh._box(collection,root,side+label,metal,(radius,1.,radius),bevel=.001)
            tubes.append((obj,tube_x,label))
    first = shot['first']+1
    split = (y-track['bar'][0])*scale*.48
    prior = scene.frame_current
    try:
        for i,level in enumerate(track['bar']):
            frame = i+first
            scene.frame_set(frame)
            corners = np.array(cam.data.view_frame(scene=scene))
            origin,_ = _case_frame(track['case'],data['size'],corners[:,:2]/-corners[:,2,None])
            root.location = cam.matrix_world@Vector(origin)
            root.rotation_quaternion = cam.matrix_world.to_quaternion()
            for field in ('location','rotation_quaternion'):
                root.keyframe_insert(field,frame=frame)
            height = (y-level)*scale
            bar.location = (center,height,0.)
            bar.keyframe_insert('location',frame=frame)
            joint = min(split,height-.008)
            for obj,tube_x,label in tubes:
                low,high = (-.01,joint) if label=='外管' else (joint,height-.006)
                obj.location = (tube_x,.5*(low+high),-.008)
                obj.scale.y = max(.001,high-low)
                obj.keyframe_insert('location',frame=frame)
                obj.keyframe_insert('scale',frame=frame)
        _visibility([root,*root.children],first,first+len(track['bar']))
    finally:
        scene.frame_set(prior)
