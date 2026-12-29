"""Recover a cropped forearm working a flat insert against a stationary fixture.

A short unsupported body box must coincide with an independently identified
hand. Neither a machine label nor an isolated foreground patch is sufficient.
"""
from pathlib import Path

import numpy as np


def _fragment(shot, people, poses, fps):
    """Only consider a single brief, unsupported crop, preserving any whole person."""
    if (len(shot.get('actors', ())) != 1 or len(people.get('tracks', ())) != 1 or len(poses) != 1
            or any(shot.get(k) for k in ('foot_contact_mode','stack_contact','vehicle_view','held_props',
                                         'fixed_support','near_seats','hand_detail','body_recovery','partials'))):
        return
    actor = shot['actors'][0]
    if any(actor.get(k) for k in ('seat_event','presence','continuity_subject','support','track_handoffs',
                                  'cropped_walk','partial','schematic','role_type','short_face')):
        return
    count = int(shot['end']-shot['first'])
    track = people['tracks'][0]
    span = track['end']-track['first']
    if (not np.isfinite(fps) or fps < 8 or not 2*fps <= count <= 18*fps
            or track['first']<0 or track['end']>count or span < 3 or span >= min(fps,.18*count)
            or actor.get('quality',{}).get('unobserved_frames',0) < .75*span):
        return
    pose = np.asarray(poses[0])
    if (pose.shape != (count,17,3) or not np.isfinite(pose).all()
            or ((pose[:,:5,2] >= .55).sum(1) >= 2).any()
            or (pose[:,[5,6,11,12,13,14,15,16],2] >= .42).any()):
        return
    # Also protect raw detections that were too weak for the filtered pose.
    source = track.get('pose_observations')
    if not source:
        return
    with np.load(source,allow_pickle=False) as ar:
        keypoints = ar['keypoints']
        if keypoints.shape != pose.shape or not np.isfinite(keypoints).all():
            return
        raw = keypoints[:,:,2]
        if ((raw[:,[5,6,11,12,13,14,15,16]] >= .40).any()
                or ((raw[:,:5] >= .5).sum(1) >= 2).sum() >= 2):
            return
    rects = {}
    size = np.tile([people['width'],people['height']],2)
    for run in track['runs']:
        if (len(run['observed']) != len(run['boxes']) or run['first'] < track['first']
                or run['first']+len(run['boxes'])>track['end']):
            return
        for j, (seen, box) in enumerate(zip(run['observed'],run['boxes'])):
            if not seen:
                continue
            rect = np.asarray(box)/size
            if (not np.isfinite(rect).all() or np.any(rect[:2]>=rect[2:])
                    or np.min(np.r_[rect[:2],1.-rect[2:]]) > .03 or np.prod(rect[2:]-rect[:2]) > .14):
                return
            rects[run['first']+j] = rect
    if len(rects) >= 3:
        return rects


def _patches(gray, background, sign):
    """Moving flat surfaces of either polarity. Measure only their exposed part."""
    import cv2
    level = cv2.GaussianBlur(gray,(7,7),1.4)
    change = sign*(level.astype('float32')-background)
    lo,hi = np.percentile(gray,[4,96])
    if hi-lo < 24:
        return []
    selected = (level>np.percentile(level,82)) if sign>0 else (level<np.percentile(level,18))
    pixels = np.uint8(selected & (change>.18*(hi-lo)))
    s = max(3,round(.02*min(gray.shape)))
    closed = cv2.morphologyEx(pixels,cv2.MORPH_CLOSE,np.ones((s,s),'uint8'))
    found = []
    for c in cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c)
        if not .014 < area/gray.size < .27:
            continue
        rect = cv2.minAreaRect(cv2.convexHull(c))
        if min(rect[1])<.42*max(rect[1]) or area<.54*np.prod(rect[1]):
            continue
        x,y,w,h = cv2.boundingRect(c)
        patch = np.zeros_like(pixels)
        patch[y:y+h,x:x+w] = pixels[y:y+h,x:x+w]
        found.append(dict(center=np.array(rect[0]),area=area,box=cv2.boxPoints(rect),
                          pixels=patch,level=float(np.median(gray[patch!=0]))))
    return found


def _stationary(rows):
    import cv2
    stable = []
    for a,b in zip(rows[::6],rows[6::6]):
        points = cv2.goodFeaturesToTrack(a['gray'],180,.01,6)
        score = 0
        if points is not None and len(points)>=12:
            dst,ok,_ = cv2.calcOpticalFlowPyrLK(a['gray'],b['gray'],points,None)
            if dst is not None:
                keep = (ok[:,0]>0) & (np.linalg.norm((points-dst)[:,0],axis=1)<.013*min(a['gray'].shape))
                if keep.sum()>=15 and np.all(np.ptp(points[keep,0],axis=0)>.35*np.array(a['gray'].shape[::-1])):
                    score = int(keep.sum())
        stable.append(score)
    return len(stable)>=3 and np.mean(np.asarray(stable)>=15)>=.75


def _moving_sheet(rows, fps):
    import cv2
    if not _stationary(rows):
        return
    bg = np.median([r['gray'] for r in rows[::4]],axis=0).astype('uint8')
    ref = cv2.GaussianBlur(bg,(7,7),1.4)
    scale = min(bg.shape)
    valid = []
    for sign in (1,-1):
        tracks = []
        for row in rows:
            for patch in _patches(row['gray'],ref,sign):
                patch['i'] = row['i']
                choices = []
                for t in tracks:
                    prev = t[-1]
                    delta = np.linalg.norm(patch['center']-prev['center'])/scale
                    if (0 < row['i']-prev['i'] <= .25*fps and delta<.16
                            and .42 < patch['area']/prev['area'] < 2.4):
                        choices.append((delta,t))
                if choices:
                    min(choices,key=lambda e:e[0])[1].append(patch)
                else:
                    tracks.append([patch])
        for t in tracks:
            span = (t[-1]['i']-t[0]['i'])/fps
            distance = np.linalg.norm(np.ptp([p['center'] for p in t],axis=0))
            if len(t)>=11 and span>=1. and distance>.22*scale:
                valid.append(t)
    # Two moving surfaces cannot safely be assigned to one hand.
    if len(valid)==1:
        return valid[0],bg


def _fixture(depth_path, bg, track):
    """Keep only stationary, distinct depth layers contiguous with the measured work area."""
    import cv2
    with np.load(depth_path,allow_pickle=False) as raw:
        depth = raw['depth']
        if depth.ndim!=3 or len(depth)<5:
            return
        rows = []
        for z in depth[::max(1,len(depth)//20)]:
            layer = cv2.resize(z.astype('float32'),bg.shape[::-1],interpolation=cv2.INTER_AREA)
            if not np.isfinite(layer).all() or np.min(layer)<=0:
                return
            rows.append(layer/np.median(layer))
    z = np.median(rows,axis=0)
    centers = np.quantile(z,[.05,.25,.5,.75,.95])
    for _ in range(12):
        labels = np.argmin(abs(z[...,None]-centers),axis=2)
        if not all((labels==j).any() for j in range(len(centers))):
            return
        centers = np.array([np.mean(z[labels==j]) for j in range(len(centers))])
    if centers[1]-centers[0]<.14 or centers[2]-centers[1]<.09:
        return
    work = np.maximum.reduce([p['pixels'] for p in track])
    if (labels[work>0]==2).mean()<.40:
        return
    keep = abs(np.asarray(rows)-z)<.15
    if (keep.mean(0)>.60).mean()<.6:
        return
    outlines = []
    tones = []
    for level in (2,1,0):
        mask = np.uint8(labels<=level)
        if level==2:
            # Separate the work plate from a similarly distant background.
            dark = np.mean([p['level']for p in track])>np.median(bg)
            ink = (bg<np.median(bg)) if dark else (bg>np.median(bg))
            mask = np.uint8((labels==level) & ink)
            kernel = np.ones((7,7),'uint8')
            mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
        contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            return
        c = max(contours,key=cv2.contourArea)
        if level==2:
            c = cv2.convexHull(c)
        if not .035 < cv2.contourArea(c)/bg.size <.72:
            return
        inside = cv2.fillPoly(np.zeros_like(mask),[c],1)
        if level==2 and inside[work>0].mean()<.45:
            return
        if level==0 and not np.any(inside & work):
            return
        poly = cv2.approxPolyDP(c,.009*min(bg.shape),True)[:,0]
        if not 4<=len(poly)<=100:
            return
        outlines.append(poly)
        tones.append(float(np.median(bg[(inside!=0)&(labels==level)])))
    if not np.isfinite(tones).all():
        return
    return dict(plate_uv=outlines[0],housing_uv=outlines[1],raised_uv=outlines[2],tones=tones)


def _sheet_pose(track):
    """Keep the film-plane angle continuous across the rectangle's equivalent corners."""
    boxes = []
    for p in track:
        box = p['box']
        if boxes:
            box = min((np.roll(box,i,axis=0) for i in range(4)),key=lambda v:np.linalg.norm(v-boxes[-1]))
        boxes.append(box)
    centers = np.mean(boxes,axis=1)
    sides = np.diff(boxes,axis=1)
    angle = np.unwrap(np.arctan2(-sides[:,0,1],sides[:,0,0]))
    dimensions = np.percentile(np.linalg.norm(sides[:,:2],axis=2),70,axis=0)
    # Suppress arbitrary quarter-turn changes on near-square partial views.
    angle = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(angle,1,mode='edge'),3),axis=1)
    return dict(panel_indices=np.array([p['i'] for p in track]),panel_uv=centers,panel_turn=angle,
                panel_dims=dimensions,panel_tone=np.median([p['level'] for p in track]))


def _matches(mask, rect):
    h,w = mask.shape
    a,b,c,d = np.rint(rect*[w,h,w,h]).astype(int)
    shared = int(mask[max(0,b):d,max(0,a):c].sum())
    return shared/max(1,mask.sum()+(c-a)*(d-b)-shared)>.35


def _edge_flow(rows, anchor, direction, fps):
    """Continue only measured texture on the exiting arm after the mask drops out."""
    import cv2
    i,axis,wrist,outline,confidence,_ = anchor
    previous = next(r['gray'] for r in rows if r['i']==i)
    scale = min(previous.shape)
    keep = cv2.fillPoly(np.zeros_like(previous),[outline.astype('int32')],255)
    y,x = np.where(keep)
    remove = np.linalg.norm(np.column_stack((x,y))-axis[1],axis=1)>.28*scale
    keep[y[remove],x[remove]] = 0
    if not np.any(keep):
        return []
    points = cv2.goodFeaturesToTrack(previous,80,.003,2,mask=keep)
    if points is None or len(points)<8:
        return []
    # Leave the entry side on the crop. Only the distal silhouette moves
    # by the forward/backward verified feature displacement.
    span = axis[1]-axis[0]
    weights = np.clip((outline-axis[0])@span/(span@span),0.,1.)
    shift = np.zeros(2)
    out = []
    for row in rows[::direction]:
        if not 0 < direction*(row['i']-i) <= fps:
            continue
        current = row['gray']
        dest,ok,_ = cv2.calcOpticalFlowPyrLK(previous,current,points,None)
        if dest is None:
            break
        back,valid,_ = cv2.calcOpticalFlowPyrLK(current,previous,dest,None)
        if back is None:
            break
        match = (ok[:,0]>0)&(valid[:,0]>0)&(np.linalg.norm(back-points,axis=2)[:,0]<1.8)
        if match.sum()<5:
            break
        deltas = dest[match,0]-points[match,0]
        delta = np.median(deltas,axis=0)
        steady = np.linalg.norm(deltas-delta,axis=1)<.025*scale
        if steady.sum()<max(5,.65*len(deltas)) or np.linalg.norm(delta)>.18*scale:
            break
        shift += delta
        tip = axis[1]+shift
        if (np.min(np.r_[tip,np.array(current.shape[::-1])-tip])<-.12*scale
                or (tip-axis[0])@span < .18*(span@span)):
            break
        motion = np.array([axis[0],tip])
        moved = outline+weights[:,None]*shift
        out.append((row['i'],motion,wrist+.8*shift,moved,confidence*steady.mean(),None))
        previous,points = current,dest[match]
    return out


def _stroke(rows, sampled, panels, rects, fps, arm, cap, grid, cancel):
    import cv2
    first,last = min(rects),max(rects)
    matches = 0
    hits = {}
    scale = min(rows[0]['gray'].shape)
    for i,pairs in sampled.items():
        limbs = pairs.get('limbs',[])
        if first<=i<=last:
            rect = rects[min(rects,key=lambda k:abs(k-i))]
            if any(_matches(m,rect) for score,m in pairs.get('palms',[])+limbs):
                matches += 1
        if i not in panels:
            continue
        gap = cv2.distanceTransform(1-panels[i]['pixels'],cv2.DIST_L2,5)
        for confidence,mask in sorted(limbs,key=lambda p:-p[0]):
            distances = gap[mask>0]
            if not len(distances) or distances.min()>.12*scale:
                continue
            for side in range(4):
                result = arm._arm(mask,side)
                if result is None or np.linalg.norm(result[0][1]-result[0][0]) < .48*scale:
                    continue
                row = (i,*result,confidence,float(distances.min()))
                hits.setdefault(side,{}).setdefault(i,row)
    if matches<3 or not hits:
        return
    order = sorted(hits,key=lambda k:-len(hits[k]))
    if len(order)>1 and len(hits[order[0]])<=len(hits[order[1]])+1:
        return
    side = order[0]
    anchors = sorted(hits[side].values(),key=lambda r:r[0])
    times = np.array([r[0] for r in anchors])
    if len(times)<7 or np.diff(times).max()>.23*fps or np.ptp(times)<.65*fps:
        return
    close = [r[0] for r in anchors if r[-1]<.04*scale]
    if len(close)<4 or np.ptp(close)<.26*fps:
        return
    # A verified short dropout may be bridged. Never join two separate reaches.
    # Track the first and last second at native cadence. Subsampling the
    # fast withdrawal can lose otherwise verifiable texture at a crop edge.
    tails = []
    for anchor,direction in ((anchors[0],-1),(anchors[-1],1)):
        start = max(0,anchor[0]+min(direction,0)*round(fps))
        stop = min(rows[-1]['i'],anchor[0]+max(direction,0)*round(fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        dense = []
        for i in range(start,stop+1):
            cancel()
            ok,image = cap.read()
            if not ok:
                return
            dense.append(dict(i=i,gray=cv2.cvtColor(cv2.resize(image,grid),cv2.COLOR_BGR2GRAY)))
        tails.append(_edge_flow(dense,anchor,direction,fps))
    first,last = tails
    all_rows = first[::-1]+anchors+last
    samples = [r[0] for r in all_rows]
    target = np.arange(samples[0],samples[-1]+1)
    fields = ('axis_uv','wrist_uv','outline_uv','confidence')
    result = {k:arm._interpolate(samples,[s[j] for s in all_rows],target) for j,k in enumerate(fields,1)}
    for a,b in zip(anchors,anchors[1:]):
        motion = arm._bridge(rows,a,b)
        if motion is None and b[0]-a[0]>np.ceil(fps/10):
            return
        for i,offset in (motion or {}).items():
            for k in fields[:3]:
                result[k][i-target[0]] += offset
    return dict(**result,indices=target,direct_observation=np.isin(target,times),entry_edge=side,
                flow_indices=np.array([r[0] for r in first+last],dtype=int),
                paired_fragment_samples=matches,adjacent_samples=close)


def _sample(cap, indices, grid, cancel):
    import cv2
    rows = []
    selected = set(indices)
    for i in range(indices[-1]+1):
        if i in selected:
            cancel()
            ok,frame = cap.read()
            if not ok:
                return []
            rows.append(dict(i=i,gray=cv2.cvtColor(cv2.resize(frame,grid),cv2.COLOR_BGR2GRAY)))
        elif not cap.grab():
            return []
    return rows


def observe(shot, people, poses, fps, folder, output, cancel):
    if __package__:
        from . import previs_detail_forearm as arm, previs_footwear
    else:
        import previs_detail_forearm as arm, previs_footwear
    try:
        rects = _fragment(shot,people,poses,fps)
    except (KeyError,ValueError,IndexError,TypeError,OSError,AttributeError,EOFError):
        return
    if not rects:
        return
    import cv2
    cap = cv2.VideoCapture(str(Path(folder)/'input.mp4'))
    try:
        size = np.array([cap.get(3),cap.get(4)],dtype=int)
        if min(size)<128:
            return
        grid = tuple(np.rint(size*min(1.,384/max(size))).astype(int))
        count = shot['end']-shot['first']
        times = np.rint(np.arange(0,count,max(1.,fps/10))).astype(int)
        rows = _sample(cap,times[times<count],grid,cancel)
        if not rows:
            return
        evidence = _moving_sheet(rows,fps)
        if evidence is None:
            return
        track,bg = evidence
        fixture = _fixture(Path(folder)/'da3-raw.npz',bg,track)
        if fixture is None:
            return
        panels = {p['i']:p for p in track}
        model = previs_footwear._model({'hand','arm','leg','foot','shoe','shoulder','head','umbrella'})
        if model is None:
            return
        sampled = {}
        cap.set(cv2.CAP_PROP_POS_FRAMES,0)
        for i in range(count):
            if i not in panels and not min(rects)<=i<=max(rects):
                if not cap.grab():
                    return
                continue
            cancel()
            ok,image = cap.read()
            if not ok:
                return
            pairs = arm._paired(arm._view(model,image,grid,False),arm._view(model,image,grid,True))
            if pairs is None or pairs.get('umbrella'):
                return
            sampled[i] = pairs
        plan = _stroke(rows,sampled,panels,rects,fps,arm,cap,grid,cancel)
        if not plan:
            return
        try:
            if __package__:
                from . import previs_sheet_reentry
            else:
                import previs_sheet_reentry
            plan.update(previs_sheet_reentry.observe(cap,count,grid,fps,plan,model,arm,cancel))
        except InterruptedError:
            raise
        except (ImportError,OSError,KeyError,ValueError,TypeError,IndexError,AttributeError,RuntimeError,cv2.error):
            # A secondary reach must never invalidate the confirmed stroke.
            pass
        np.savez_compressed(output,**plan,**fixture,**_sheet_pose(track),size=grid,
                            schema='octap.visible_limb_contour.v1',model_sha256=previs_footwear.MODEL_SHA)
        return dict(kind='sheet',mode='AUTO',method='stationary_fixture_and_moving_panel',
                    observations=str(output),samples=int(plan['direct_observation'].sum()),
                    fragment_samples=plan['paired_fragment_samples'],adjacent_samples=plan['adjacent_samples'],
                    surface_samples=len(track))
    except InterruptedError:
        raise
    except (ImportError,OSError,KeyError,ValueError,TypeError,IndexError,AttributeError,RuntimeError,
            cv2.error,np.linalg.LinAlgError):
        return
    finally:
        cap.release()


def _slices(points, cross, heights, span, *, ordered=False):
    """Projected silhouette intervals at fixed rows, including partial crops."""
    xy = np.asarray(points)
    n = xy.shape[1]
    if ordered:
        a,b = np.arange(n),np.roll(np.arange(n),1)
    else:
        # The silhouette of a convex block is spanned by its projected corners.
        a,b = np.triu_indices(n,1)
    u,v = xy[:,a],xy[:,b]
    t = heights[:,None]-u[:,None,:,1-cross]
    diff = (v-u)[:,None]
    dy = diff[:,:,:,1-cross]
    f = t/np.where(abs(dy)>1.e-8,dy,1.)
    inside = (f>=0.)&(f<=1.)&(abs(dy)>1.e-8)
    x = u[:,None,:,cross]+f*diff[:,:,:,cross]
    lo = np.where(inside,x,span).min(-1).clip(0,span)
    hi = np.where(inside,x,0.).max(-1).clip(0,span)
    return np.minimum(lo,hi),hi


def _fit_crop(section, forward, rays, slopes, data):
    """Fit one depth scale and pitch per take. Keep the unseen elbow outside the crop."""
    from .previs_detail_hand import _axes, _unit

    size = data['size']
    origins = np.array([slopes[:,0].min(),slopes[:,1].max()])
    unit = np.ptp(slopes,axis=0)*[1.,-1.]/size
    tip = origins+data['axis_uv'][:,1]*unit
    cap = np.column_stack((tip,-np.ones(len(tip))))
    edge = int(data['entry_edge'])
    along = edge%2
    across = 1-along
    ends = section@forward
    far = ends>np.median(ends)
    terminal = np.mean(section[far],axis=0)
    samples = np.flatnonzero(data['direct_observation'])
    if len(samples)>32:
        samples = samples[np.rint(np.linspace(0,len(samples)-1,32)).astype(int)]
    scales = np.linspace(.9,1.9,21)
    pitches = np.linspace(-.7,.3,11)
    factors,theta = np.meshgrid(scales,pitches)
    factors,theta = factors.ravel(),theta.ravel()
    costs = []
    trials = []
    depth = float(np.median([rays[i][2] for i in samples]))
    for i,(world,_,_,rotation) in enumerate(rays):
        cam = world[:3,:3]
        local = cam.T@rotation
        view = local@forward
        lateral = _unit([-view[1],view[0],0.])
        reference = _axes(view,lateral).T@local
        direction = np.tile(view,(len(theta),1))
        direction[:,2] = theta
        direction /= np.linalg.norm(direction,axis=1)[:,None]
        basis = np.stack((direction,np.broadcast_to(lateral,direction.shape),
                          np.cross(direction,lateral)),axis=2)
        orient = basis@reference
        target = cap[i]*(factors*depth-(orient@terminal)[:,2])[:,None]
        wrist = target-orient@terminal
        points = wrist[:,None]+section@orient.transpose(0,2,1)
        uv = (points[:,:,:2]/np.maximum(-points[:,:,2:],1.e-4)-origins)/unit
        proximal = uv[:,~far,along]
        beyond = -proximal.max(1) if edge<2 else proximal.min(1)-size[along]
        if i in samples:
            rows = (np.arange(16)+.5)*size[along]/16.
            lo,hi = _slices(uv,across,rows,size[across])
            ref = data['outline_uv'][i][None]
            a,b = _slices(ref,across,rows,size[across],ordered=True)
            shared = np.maximum(0.,np.minimum(hi,b)-np.maximum(lo,a)).sum(1)
            union = (hi-lo+b-a).sum(1)-shared
            cost = 1.-shared/np.maximum(1.,union)
            cost += 3.*np.maximum(0.,-beyond)/size[along]
            cost[np.max(points[:,:,2],axis=1)>=-.04] = np.inf
            costs.append(cost)
        trials.append((wrist,orient))
    c = np.asarray(costs)
    loss = np.median(c,axis=0)+.25*c.max(0)
    choice = int(np.argmin(loss))
    return [(world,world[:3,3]+world[:3,:3]@w[choice],world[:3,:3]@o[choice],-w[choice,2])
            for (world,*_), (w,o) in zip(rays,trials)]


def pose(data,rest,vertices,weights,side,rays,slopes):
    """Use the existing block. Only the wrist's screen direction is observed."""
    from .previs_detail_hand import _axes, _align, _unit
    shoulder,elbow,hand = 16+side,18+side,20+side
    section = vertices[weights[:,elbow]>.55]-rest[hand]
    forward = _unit(rest[hand]-rest[elbow])
    fitted = _fit_crop(section,forward,rays,slopes,data)
    body_basis = _axes(rest[16]-rest[17],rest[12]-rest[0])
    # The short edge and the side nearest the incoming arm determine a
    # framing prior only. Do not claim anatomical handedness or a new cast.
    edge = int(data['entry_edge'])
    up2 = np.array([(-1.,0.),(0.,1.),(1.,0.),(0.,-1.)][edge])
    outside2 = np.roll(up2,1)
    p = np.median(data['wrist_uv']/data['size'],axis=0)-.5
    if outside2@(p*[1.,-1.])<0:
        outside2 *= -1.
    roots,rotations = [],[]
    for world,wrist,local,_ in fitted:
        up = world[:3,:2]@up2
        outside = world[:3,:2]@outside2
        front = world[:3,2]
        left = (1. if side else -1.)*_unit(outside+.24*front)
        body = _axes(left,up)@body_basis.T
        upper = _unit(-.54*outside-.75*up+.22*front)
        point = wrist-local@(rest[hand]-rest[elbow])
        socket = point-upper*np.linalg.norm(rest[elbow]-rest[shoulder])
        roots.append(socket-body@(rest[shoulder]-rest[0]))
        rot = np.tile(body,(24,1,1))
        rot[shoulder] = _align(body@(rest[elbow]-rest[shoulder]),upper,up)@body
        rot[elbow] = rot[hand] = rot[22+side] = local
        rotations.append(rot)
    far = max(depth-np.min((section@local.T)@world[:3,2]) for world,_,local,depth in fitted)
    return np.asarray(rotations),np.asarray(roots),far


def add_fixture(context, cam, shot, data, depth):
    """Extrude only the layers visible in the stationary median depth field."""
    from . import previs_prop_mesh as mesh
    from .previs_scene import _visibility
    scene = context.scene
    first = int(shot['first'])+1
    end = int(shot['end'])+1
    col = scene.collection
    root = mesh._root(col,f"镜头 {shot['id']} · 台面操作")
    root.rotation_mode = 'QUATERNION'
    prior = scene.frame_current
    try:
        scene.frame_set(first)
        frame = np.asarray(cam.data.view_frame(scene=scene))
        slopes = frame[:,:2]/-frame[:,2,None]
        unit = np.ptp(slopes,axis=0)*[1.,-1.]/data['size']
        origin = np.array([slopes[:,0].min(),slopes[:,1].max()])
        def tone(value):
            v = int(np.clip(value,50,222))
            return mesh._material('WorkSurface',f'{v:02X}'*3)
        scale = abs(unit[0])*depth*min(data['size'])
        plate = depth+.016*scale
        def layer(name,coords,level,thickness,value):
            contour = (origin+coords*unit)*level
            if np.sum(np.cross(np.c_[contour,np.zeros(len(contour))],
                                np.c_[np.roll(contour,-1,axis=0),np.zeros(len(contour))])[:,2])<0:
                contour = contour[::-1]
            geo = mesh._Geometry()
            n = len(contour)
            for z in (-level,-level-thickness):
                for x,y in contour:
                    geo.point((x,y,z))
            geo.face(range(n),smooth=False)
            geo.face(range(2*n-1,n-1,-1),smooth=False)
            for a in range(n):
                b = (a+1)%n
                geo.face((b,a,n+a,n+b),smooth=False)
            geo.attach(col,root,name,tone(value))
        # The plate, upper housing and raised part have different, observed
        # silhouettes. Keep the paper on the measured plate, under its lip.
        layer('底板',data['plate_uv'],plate,.05*scale,data['tones'][0])
        layer('机身',data['housing_uv'],plate-.08*scale,.065*scale,max(168.,data['tones'][1]))
        layer('上部构件',data['raised_uv'],plate-.14*scale,.06*scale,max(115.,data['tones'][2]))
        times = data['panel_indices']
        z = plate-.009*scale
        dims = data['panel_dims']*abs(unit)*z
        sheet = mesh._box(col,root,'片材',tone(data['panel_tone']),(*dims,.008*scale),bevel=.001*scale)
        for i,uv,angle in zip(times,data['panel_uv'],data['panel_turn']):
            sheet.location = (*((origin+uv*unit)*z),-z)
            sheet.rotation_euler.z = float(angle)
            sheet.keyframe_insert('location',frame=first+int(i))
            sheet.keyframe_insert('rotation_euler',index=2,frame=first+int(i))
        for f in range(first,end):
            scene.frame_set(f)
            root.location = cam.matrix_world.translation
            root.rotation_quaternion = cam.matrix_world.to_quaternion()
            root.keyframe_insert('location',frame=f)
            root.keyframe_insert('rotation_quaternion',frame=f)
        _visibility([root,*(o for o in root.children if o!=sheet)],first,end)
        _visibility([sheet],first+int(times[0]),first+int(times[-1])+1)
    finally:
        scene.frame_set(prior)
