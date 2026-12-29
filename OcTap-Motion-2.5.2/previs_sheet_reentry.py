"""Reacquire independently observed reaches after the original sheet has left."""
import numpy as np


def _box(mask):
    y,x = np.nonzero(mask)
    if not len(x):
        return
    return np.array([x.min(), y.min(), x.max()+1, y.max()+1])


def _score(box,other):
    overlap = np.prod(np.maximum(0,np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2])))
    return overlap/max(1,np.prod(box[2:]-box[:2])+np.prod(other[2:]-other[:2])-overlap)


def _edge(anchors):
    # Choose a shared crop boundary. A corner alone cannot determine it.
    candidates=[]
    for k in range(4):
        rows={}
        for t,pairs in anchors.items():
            group=[]
            for score,mask in sorted(pairs,key=lambda row:-row[0]):
                if score<.022:
                    continue
                crop = np.rot90(mask,k)
                h,w = crop.shape
                bounds = _box(crop)
                if (bounds is None or bounds[1]>.025*h or bounds[3]>.42*h or bounds[3]<.065*h
                        or not .06*w < bounds[2]-bounds[0] < .34*w
                        or any(_score(bounds,b)>.3 for b,_ in group)):
                    continue
                group.append((bounds,crop))
            if 0<len(group)<=2:
                rows[t]=group
        pairs=[t for t,g in rows.items() if len(g)==2]
        if len(rows)>=4 and len(pairs)>=2:
            candidates.append((k,rows))
    if len(candidates)==1:
        return candidates[0]


def _samples(images,start,anchors,fps):
    import cv2
    # Work in a boundary strip at native cadence. Learn colour from the
    # measured masks, never from a preset skin or sleeve colour.
    h,w = images[0].shape[:2]
    colors = np.concatenate([images[t-start][m[:h]>0] for t,row in anchors.items() for _,m in row])
    center = np.median(colors,axis=0)
    spread = np.maximum([10,4,4],np.median(abs(colors-center),axis=0)*1.48)
    clean = min(min(anchors)-start,round(.55*fps))
    if clean<max(3,.15*fps):
        return
    background = np.median(images[:clean],axis=0)
    reference = np.concatenate([background[m[:h]>0] for row in anchors.values() for _,m in row])
    chroma = center[1:]-np.median(reference,axis=0)[1:]
    tracks=[]
    for tick,image in enumerate(images,start):
        distance = np.linalg.norm((image-center)/spread,axis=2)
        changed = np.linalg.norm(image-background,axis=2)
        active = (distance<2.65)&(changed>26)
        if np.linalg.norm(chroma)>4:
            active &= ((image[:,:,1:]-background[:,:,1:])@chroma) > .25*(chroma@chroma)
        mask = np.uint8(active)
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        _,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
        used=set()
        for label,(x,y,dx,dy,area) in enumerate(stats[1:],1):
            if (y>.05*h or y+dy>=h or area<.004*w*h or not .04*w<dx<.32*w
                    or dy<.05*h or area<.14*dx*dy):
                continue
            region = np.uint8(labels==label)
            b = np.array([x,y,x+dx,y+dy])
            direct = any(_score(b,q)>.36 and np.sum(region & m[:h])>.45*area
                         for q,m in anchors.get(tick,()))
            previous = [(_score(b,r[-1][1]),i) for i,r in enumerate(tracks)
                        if i not in used and r[-1][0]==tick-1]
            score,slot = max(previous,default=(0.,0))
            if score<.17:
                slot=len(tracks)
                tracks.append([])
            used.add(slot)
            # Use the visible tip region, suppressing thin shadows.
            yy,xx=np.nonzero(region)
            tip = np.percentile(yy,97)
            u = np.median(xx[yy>tip*.65])
            tracks[slot].append((tick,b,direct,np.array([u,tip,dx])))
    valid = [r for r in tracks if len(r)>=max(4,.18*fps)]
    selected = [r for r in valid if any(m[2] for m in r)]
    pending = [r for r in valid if not any(m[2] for m in r)]
    # A raised fitting can divide the same moving silhouette. Follow a
    # split back only where consecutive components physically meet and
    # no other confirmed track can also claim the fragment.
    for frag in reversed(pending):
        a = frag[-1][0]
        owners = []
        for i,trace in enumerate(selected):
            b = trace[0][0]
            if not (0<=a-b<max(2,.14*fps) and frag[0][0]<b
                    and next(q[0] for q in trace if q[2])-frag[0][0]<1.5*fps):
                continue
            for p,q in zip(frag[-(a-b+1):],trace):
                u,v = p[1],q[1]
                if (max(u[2],v[2])-min(u[0],v[0])>.23*w
                        or max(u[0],v[0])-min(u[2],v[2])>.035*w
                        or abs(u[3]-v[3])>.26*h):
                    break
            else:
                owners.append(i)
        if len(owners)==1:
            trace = selected[owners[0]]
            trace[:0] = frag[:trace[0][0]-frag[0][0]]
    return selected


def _events(images,start,anchors,edge,fps):
    from scipy.ndimage import gaussian_filter1d, median_filter
    traces = _samples(images,start,anchors,fps)
    if not traces:
        return {}
    # Horizontal order is a framing convention only. Do not infer handedness
    # or join separate reaches across periods with no contour.
    width = images[0].shape[1]
    slots = {}
    for idx,trace in enumerate(traces):
        raw = np.asarray([r[3] for r in trace])
        filtered = gaussian_filter1d(median_filter(raw,size=(3,1),mode='nearest'),
                                     max(.65,.032*fps),axis=0,mode='nearest')
        for (t,box,direct,_),sample in zip(trace,filtered):
            slots.setdefault(t,[]).append((sample,direct,idx))
    both = sorted(t for t,v in slots.items() if len(v)==2 and all(p[1] for p in v))
    if len(both)<2 or any(len(v)>2 for v in slots.values()):
        return {}
    middle = np.median([np.mean([p[0][0] for p in slots[t]])for t in both])
    sides = {}
    for group in slots.values():
        if len(group)==2:
            for side,(_,_,idx) in enumerate(sorted(group,key=lambda x:x[0][0])):
                if sides.setdefault(idx,side)!=side:
                    return {}
    for idx,trace in enumerate(traces):
        if idx not in sides:
            sides[idx] = int(np.median([r[3][0] for r in trace])>middle)
    ticks = np.array(sorted(slots))
    marks = np.zeros((len(ticks),2,3))
    observed = np.zeros((len(ticks),2),bool)
    for i,t in enumerate(ticks):
        group = sorted(slots[t],key=lambda x:x[0][0])
        if len(group)==2 and group[1][0][0]-group[0][0][0]<.15*width:
            return {}
        for sample,direct,idx in group:
            side = sides[idx]
            marks[i,side] = sample
            observed[i,side] = direct
    return dict(reach_indices=ticks,reach_edge=edge,reach_samples=marks,reach_direct=observed)


def observe(cap,count,grid,fps,plan,model,arm,cancel):
    """A stationary appliance and a first reach were established by the caller."""
    import cv2
    start = int(plan['indices'][-1])+max(2,round(.25*fps))
    if (count-start<fps or (count-start)*np.prod(grid)>120_000_000
            or not cap.set(cv2.CAP_PROP_POS_FRAMES,start)):
        return {}
    step = max(1,round(fps/5),int(np.ceil((count-start)/80)))
    anchors={}
    for t in range(start,count):
        cancel()
        if t%step and t!=count-1:
            if not cap.grab():
                return {}
            continue
        ok,image = cap.read()
        if not ok:
            return {}
        pairs = arm._paired(arm._view(model,image,grid,False),arm._view(model,image,grid,True))
        if pairs and pairs.get('umbrella'):
            return {}
        if pairs:
            anchors[t] = pairs.get('palms',())
    result = _edge(anchors)
    if not result:
        return {}
    edge,rows = result
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,start):
        return {}
    images=[]
    for t in range(start,count):
        cancel()
        ok,image = cap.read()
        if not ok:
            return {}
        canonical = np.rot90(cv2.resize(image,grid),edge)
        strip = canonical[:round(.47*len(canonical))]
        images.append(cv2.cvtColor(strip,cv2.COLOR_BGR2LAB))
    return _events(images,start,rows,edge,fps)


def fit(scene,cam,data,first,count,rest,vertices,weights):
    """Keep one native body. Put each observed block tip on its own image ray."""
    from .previs_detail_hand import _axes, _unit, _align, _hand_shape, _elbow
    if not {'reach_indices','reach_samples','reach_edge'}.issubset(data):
        return
    indices = data['reach_indices']
    marks = data['reach_samples']
    edge = np.asarray(data['reach_edge'])
    if edge.ndim!=0 or edge.dtype.kind not in 'iu':
        return
    k = int(edge)
    if (indices.ndim!=1 or len(indices)<3 or indices.dtype.kind not in 'iu'
            or indices[0]<=data['indices'][-1]+1 or indices[-1]>=count
            or not np.all(indices[1:]>indices[:-1]) or k not in range(4)
            or marks.shape!=(len(indices),2,3) or marks.dtype.kind not in 'fiu'
            or not np.isfinite(marks).all() or np.any(marks<0)
            or not np.all((marks[:,:,2]>0).any(1))):
        return
    across = np.array([(1.,0.),(0.,-1.),(-1.,0.),(0.,1.)][k])
    outer = np.array([-across[1],across[0]])
    width = data['size'][k%2]
    if np.any(marks[:,:,::2]>width) or np.any(marks[:,:,1]>data['size'][1-k%2]):
        return
    shoulders = rest[[16,17]]
    midpoint = shoulders.mean(0)
    basis = _axes(shoulders[0]-shoulders[1],rest[12]-rest[0])
    tips = np.array([_hand_shape(rest,vertices,weights,s)['end'] for s in (0,1)])
    lengths = np.linalg.norm(rest[[18,19]]-shoulders,axis=1)
    radius = np.linalg.norm(tips-rest[[18,19]],axis=1)
    extent = np.median(marks[:,:,2][marks[:,:,2]>0])
    caps = [vertices[weights[:,18+s]>.55]-tips[s] for s in (0,1)]
    if any(len(c)!=8 for c in caps):
        return
    caps = [c[np.argsort(np.linalg.norm(c,axis=1))[:4]] for c in caps]
    breadth = np.sqrt(2.)*np.median(np.linalg.norm(caps,axis=2))
    pitch = breadth/extent
    if not .00025<pitch<.01:
        return
    rotations=[]
    roots=[]
    previous = scene.frame_current
    try:
        for tick,xy in zip(indices,marks):
            scene.frame_set(int(first+tick))
            matrix = np.asarray(cam.matrix_world)
            slopes = np.asarray(cam.data.view_frame(scene=scene))
            slopes = slopes[:,:2]/-slopes[:,2,None]
            left = (slopes@across).min()
            margin = (slopes@outer).max()
            depth = pitch*width/np.ptp(slopes@across)
            lateral = matrix[:3,:2]@across
            outside = matrix[:3,:2]@outer
            look = -matrix[:3,2]
            ray = look+margin*outside
            normal = _unit(outside-margin*look)
            body = _axes(-lateral,-ray)@basis.T
            shift = (shoulders-midpoint)@body.T
            start = matrix[:3,3]+depth*(ray+left*lateral)
            measured = xy[:,2]>0
            center = np.mean((xy[:,0]*pitch-shift@lateral)[measured])
            anchor = start+center*lateral+.72*np.mean(radius)*normal
            rot = np.tile(body,(24,1,1))
            for side in (0,1):
                shoulder = anchor+shift[side]
                if measured[side]:
                    u,v,_ = xy[side]
                    goal = start+pitch*(u*lateral-v*outside)
                else:
                    goal = shoulder-.31*radius[side]*normal
                prior = shoulder-radius[side]*_unit(ray)
                sh,el,wr,kn = (j+side for j in (16,18,20,22))
                for step in range(3):
                    elbow,actual = _elbow(shoulder,goal,prior,lengths[side],radius[side])
                    if np.linalg.norm(actual-goal)>.015*breadth or (elbow-start)@normal<.65*breadth:
                        return
                    upper = _align(body@(rest[el]-rest[sh]),elbow-shoulder,lateral)@body
                    lower = _align(upper@(tips[side]-rest[el]),goal-elbow,lateral)@upper
                    if not measured[side] or step==2:
                        break
                    # Match the projected square end, not the wrist joint.
                    points = goal-matrix[:3,3]+caps[side]@lower.T
                    if np.min(points@look)<=cam.data.clip_start:
                        return
                    extent = (margin-np.min((points@outside)/(points@look)))*depth
                    goal += outside*(extent-v*pitch)
                rot[sh] = upper
                rot[el] = rot[wr] = rot[kn] = lower
            roots.append(anchor-body@(midpoint-rest[0]))
            rotations.append(rot)
    finally:
        scene.frame_set(previous)
    return np.asarray(rotations),np.asarray(roots),first+indices.astype(int)
