"""Recover two tracked close-ups separated by an edge exit and a crossing.

The detector can issue a new ID to the same head after cropping. Use the
short rejected tracks only when two separate appearances are witnessed on
the same edge, and a compact returning silhouette crosses the rear head.
"""
from pathlib import Path
import numpy as np


def _samples(folder, n):
    try:
        from .storage import read_json
    except ImportError:
        from storage import read_json
    records = read_json(folder/'people-detections.json', []) or []
    meta = read_json(folder/'people.json', {}) or {}
    frames = meta.get('decoded_source_frames', [])
    results = {}
    for i, row in zip(frames, records):
        if not isinstance(i, int) or not 0 <= i < n:
            continue
        for hit in row:
            score = float(hit.get('confidence', 0))
            if score < .44:
                continue
            key = str(hit['id'])
            record = results.setdefault(key, {})
            if score > record.get(i, (0.,))[0]:
                record[i] = (score, hit['box'])
    return {key:{i:np.asarray(box,float) for i,(_,box) in row.items()} for key,row in results.items()}


def _crop(boxes, size, side):
    if not boxes:
        return False
    w,h = size
    b = np.array(list(boxes.values()))
    edge = b[:,0] if side < 0 else w-b[:,2]
    return (np.median(edge) < .12*w and np.median(b[:,3]) > .78*h
            and .23*h < np.median(b[:,3]-b[:,1]) < .80*h)


def _head(image, box, side):
    # Back-of-head landmark, independent of the changing width of a
    # shoulders+arms box. Reject legs, backdrop and full-width garments.
    import cv2
    h,w = image.shape[:2]
    x,y,u,v = np.clip(np.rint(box).astype(int),[0,0,0,0],[w,h,w,h])
    if min(u-x,v-y)<h*.18:
        return
    crop = cv2.cvtColor(image[y:v,x:u],cv2.COLOR_BGR2GRAY)
    threshold = min(44., np.percentile(crop, 16.)+7.)
    mask = np.uint8(crop <= threshold)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7,7),np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13,13),np.uint8))
    candidates = []
    for left,top,bw,bh,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if not (.12*h < bw < .62*h and .15*h < bh < .60*h and .35 < bw/bh < 1.8
                and .025 < area/h**2 < .20 and area > .4*bw*bh):
            continue
        px = left+x+.5*bw
        py = top+y+.5*bh
        if max(bw,bh)>.5*h:
            component = mask[top:top+bh,left:left+bw]
            peak,center = cv2.minMaxLoc(cv2.distanceTransform(np.pad(component,1),cv2.DIST_L2,5))[1::2]
            if peak<.10*h:
                continue
            px,py=left+x+center[0]-1,top+y+center[1]-1
        if side*(px-(x+u)*.5) > .26*(u-x):
            continue
        candidates.append((area, px, py, max(bh,bw)))
    if candidates:
        return np.asarray(max(candidates)[1:],float)


def _runs(shot, data, folder):
    n = shot['end']-shot['first']
    fps = data['fps']
    if not 1.0*fps <= n <= 8*fps or len(shot['actors']) != 2:
        return
    rows = []
    for actor in shot['actors']:
        ids = actor.get('source_person_ids', [])
        if len(ids)!=1 or not actor.get('raw') or actor.get('schematic') or actor.get('presence'):
            return
        with np.load(actor['data'],allow_pickle=False) as body:
            ix = body['indices']
        if len(ix)<.55*fps or not np.all(np.diff(ix)==1):
            return
        rows.append((actor, str(ids[0]), int(ix[0]), int(ix[-1])))
    near, far = sorted(rows, key=lambda r:r[-1])
    if near[1]==far[1] or not .52*fps<=n-1-near[3]<=1.75*fps or not 0<=n-1-far[3]<=.15*fps:
        return
    if near[3]-max(near[2],far[2])<.35*fps:
        return
    w,h = data['width'],data['height']
    hits = _samples(folder,n)
    if any(r[1] not in hits for r in rows):
        return
    center = lambda b: .5*(b[0]+b[2])
    edge = near[3]
    far_boxes = hits[far[1]]
    if edge+1 not in far_boxes:
        return
    side = 1 if center(far_boxes[edge+1]) < w/2 else -1
    short = [row for key,row in hits.items() if key not in (near[1],far[1])
             and len(row)>=max(4,.22*fps) and min(row)>=edge-1 and _crop(row,(w,h),side)]
    if len(short)!=2:
        return
    exiting,returning = sorted(short,key=min)
    if not -1<=min(exiting)-edge<=2 or not .1*fps<=min(returning)-max(exiting)<=.62*fps:
        return
    if max(returning)!=n-1 or (center(returning[min(returning)])-center(returning[n-1]))*side<.21*w:
        return
    if side*(center(exiting[min(exiting)])-center(far_boxes[edge+1]))<.27*w:
        return
    if any(k not in (near[1],far[1]) and r is not exiting and r is not returning
           and len(r)>.22*fps for k,r in hits.items()):
        return
    return near,far,exiting,returning,side,far_boxes


def _prefix_path(run, other, tracks, depth, size, fps):
    """An end extension must not erase a verified first exposure."""
    first = run[2]
    boxes = tracks.get(run[1], {})
    if (not 0 < first < other[2] or first > .30*fps
            or any(i not in boxes for i in range(1, first+1))
            or any(i <= first for key, hits in tracks.items() if key != run[1] for i in hits)):
        return
    rows = np.arange(first,-1,-1)
    bounds = np.array([boxes[max(1,i)] for i in rows],dtype=float)
    w,h = size
    if 0 in boxes:
        bounds[-1] = boxes[0]
    else:
        # Recover only a single untracked exposure. Require a distinct nearer
        # surface inside the next box, with background visible on both sides.
        if depth is None or depth.ndim!=2 or not np.isfinite(depth).all():
            return
        sy,sx = np.array(depth.shape)/[h,w]
        x,y,r,b = np.rint(bounds[-1]*[sx,sy,sx,sy]).astype(int)
        if not (2 < x < r-8 and r < depth.shape[1]-2 and 0<=y<b-8 and b<=len(depth)):
            return
        near = depth[y+(b-y)//10:b-(b-y)//6]
        middle = np.median(near[:,x+(r-x)//4:r-(r-x)//4])
        back = min(np.median(near[:,:x]),np.median(near[:,r:]))
        if not 0 < middle < .82*back:
            return
        mask = near < (middle+back)*.5
        if mask[:,x:r].mean()<.42 or max(mask[:,:x].mean(),mask[:,r:].mean())>.12:
            return
        shift = np.median(np.nonzero(mask)[1])/sx - (bounds[-1,0]+bounds[-1,2])*.5
        bounds[-1,[0,2]] += shift
    centers = (bounds[:,:2]+bounds[:,2:])*.5
    if (not np.isfinite(bounds).all() or np.any(bounds[:,2:]-bounds[:,:2]<[.28*w,.42*h])
            or np.max(np.abs(np.diff(centers,axis=0))/[w,h])>.12):
        return
    return rows,centers,bounds.tolist()


def _first_depth(path):
    import zipfile
    try:
        with np.load(path,allow_pickle=False) as z:
            indices = z['indices']
            if len(indices) and indices[0]==0:
                return z['depth'][0]
    except (IndexError,KeyError,ValueError,OSError,TypeError,zipfile.BadZipFile,EOFError):
        return


def folded_release(before, after, height, fps):
    """Preserve a rapid high-knee release witnessed in both views and the solved skeleton."""
    present = before['present']
    if before['visible_ankles'].any(1).sum()>.15*present.sum():
        return
    points,raw = before['source']
    hips,knees = points[:,11:13],points[:,13:15]
    raised = present & (knees[:,:,2].min(1)>.60) & (raw.min(1)>72.)
    paired = (hips[:,:,2].min(1)>.60) & ((hips[:,:,1]-knees[:,:,1]).min(1)>.22*height)
    descent = np.diff(knees[:,:,1],axis=0).min(1)>max(.06,2.5/fps)*height
    hits = np.flatnonzero(raised[1:] & raised[:-1] & paired[1:] & descent)+1
    if not len(hits) or hits[-1]>.30*fps or not present[:hits[-1]+1].all():
        return
    active = np.unique(np.r_[hits-1,hits])
    old = before['angles'][active].min(1)
    new = after['angles'][active].min(1)
    if np.any((old>70.) & (old-new>50.)):
        return int(hits[-1])


def recover(shot, folder, data, output, cancel):
    if any(shot.get(k) for k in ('held_props','detail_proxy','contact_groups','paired_head_framing')):
        return
    folder = Path(folder)
    runs = _runs(shot,data,folder)
    if not runs:
        return
    import cv2
    try:
        from .previs_crop_continuity import write_extension
    except ImportError:
        from previs_crop_continuity import write_extension
    near,far,exiting,returning,side,far_boxes = runs
    n = shot['end']-shot['first']
    w,h = data['width'],data['height']
    k = near[3]
    hits = {**exiting,**returning}
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    size = np.array([640, round(640*h/w)])
    scale = size/[w,h]
    centers = {}
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-data['fps'])>.05:
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES,k)
        for i in range(k,n):
            cancel()
            ok,im = cap.read()
            if not ok:
                return
            if i not in hits:
                continue
            im = cv2.resize(im,tuple(size),interpolation=cv2.INTER_AREA)
            head = _head(im,hits[i]*np.tile(scale,2),side)
            if head is not None:
                centers[i]=head/scale[0]
    finally:
        cap.release()
    for segment in (exiting, returning):
        if sum(i in centers for i in segment) < .55*len(segment):
            return
    if n-1 not in centers or (centers[n-1][0]-.5*w)*side>0:
        return
    radius = float(np.median([v[2] for v in centers.values()]))*.5
    outside = w*(1 if side>0 else 0)+side*6.3*radius
    for i in range(max(exiting)+3,min(returning)-2):
        centers[i]=np.array([outside,h*.72,radius*2])
    rows = np.arange(k,n)
    ordered = sorted(centers)
    xy = np.column_stack([np.interp(rows,ordered,[centers[i][j]for i in ordered])for j in range(2)])
    xy[1:-1]=(xy[:-2]+2*xy[1:-1]+xy[2:])*.25
    if np.max(np.linalg.norm(np.diff(xy,axis=0),axis=1))>.28*w:
        return
    previous = near[2:4]
    box = np.rint(np.c_[xy-radius,xy+radius]).astype(int)
    paths = [(rows,xy,box.tolist())]
    if 0 < near[2] < far[2] and near[2] <= .30*data['fps']:
        tracks = _samples(folder,n)
        depth = None if 0 in tracks.get(near[1],{}) else _first_depth(folder/'da3-raw.npz')
        prefix = _prefix_path(near,far,tracks,depth,(w,h),data['fps'])
        if prefix is not None:
            paths.append(prefix)
    write_extension(near[0],shot,output,paths,[previous[0],k+1],'returning_crop')
    if not near[0].get('presence',{}).get('returning_crop'):
        return
    near[0]['crop_return'] = dict(edge=k,centers=xy.round(2).tolist(),radius=radius,side=side,
                                  measured=sorted(i for i in centers if i in hits))
    b = far[3]
    far[0]['crop_return'] = dict(edge=k,radius=radius,side=side,returning=min(returning))
    if b>=n-1:
        return
    # Only bridge the last few samples of the *other* already visible
    # performer behind an independently witnessed foreground crossing.
    if not all(i in far_boxes for i in range(b-3,b+1)):
        return
    path = np.array([far_boxes[i] for i in range(b-3,b+1)])
    delta = np.clip(np.median(np.diff(path[:,:2]+path[:,2:],axis=0)*.5,axis=0),
                    [-.065*w,-.035*h],[.065*w,.035*h])
    rows = np.arange(b,n)
    offsets = (rows-b)[:,None]*delta
    boxes = path[-1]+np.tile(offsets,2)
    write_extension(far[0],shot,output,[(rows,offsets,boxes.tolist())],[far[2],b+1],'behind_crossing')


def _aim(rotation, rest, joint, child, direction, factor):
    # Shortest-arc transport keeps the twist of the measured pose.
    direction = np.asarray(direction,float)
    direction /= np.linalg.norm(direction)
    axis = rotation[joint] @ (rest[child]-rest[joint])
    axis /= np.linalg.norm(axis)
    cross = np.cross(axis,direction)
    norm = np.linalg.norm(cross)
    if norm<1.e-7:
        return
    a = np.arctan2(norm,axis@direction)*factor
    x,y,z = cross/norm
    skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    rotation[joint] = (np.eye(3)+np.sin(a)*skew+(1.-np.cos(a))*skew@skew)@rotation[joint]


def fit(actor, indices, rotations, roots, rest, cameras, ks, fps):
    from .previs_deck_contact import _positions
    info = actor['crop_return']
    k = info['edge']
    near = 'centers' in info
    selected = np.flatnonzero(indices>k)
    if not len(selected):
        return rotations,roots
    rows = indices[selected]-k
    centers = np.asarray(info['centers'])[rows] if near else None
    aligned = rotations.copy()
    out = roots.copy()
    positions = _positions(rotations,roots,rest)
    for a,i in enumerate(selected):
        view = cameras[i]
        basis = view[:3,:3] @ np.diag([1.,-1.,-1.])
        head = positions[i,15]
        if near:
            head = head+rotations[i,15]@np.array([0.,.077,-.012])
        delta = basis.T@(head-view[:3,3])
        if delta[2]<.1:
            continue
        focal = ks[i,0,0]
        px = delta[:2]*focal/delta[2]+ks[i,:2,2]
        t = min(1.,rows[a]/(.24*fps))
        strength = t*t*(3.-2.*t)
        depth = focal*.132/info['radius']
        if near:
            # The foreground head occludes the rear face. Preserve this
            # ordering as the back-facing silhouette re-enters the picture.
            target = centers[a]
            target_depth = np.clip(depth*.90,.84,1.25)
            for s,arm in ((-1,16),(1,17)):
                sign = np.sign((positions[i,arm]-head)@basis[:,0]) or s
                _aim(aligned[i],rest,arm,arm+2,rotations[i,0]@np.array([-(.44 if arm==16 else .63)*sign,-1.,.16]),strength)
                _aim(aligned[i],rest,arm+2,arm+4,rotations[i,0]@np.array([.13*sign,-1.,.28]),strength)
        else:
            # The near shoulder crosses the edge-side forearm. Lower the
            # unobserved elbow toward the torso side instead of freezing
            # the final, fully extended reach throughout the occlusion.
            arm = 16 if (positions[i,16]-head)@basis[:,0]*info['side']>0 else 17
            fade = float(np.clip((indices[i]-info['returning'])/(.35*fps),0.,1.))
            if fade>0:
                _aim(aligned[i],rest,arm,arm+2,basis@np.array([.62*info['side'],1.,.08]),fade)
                _aim(aligned[i],rest,arm+2,arm+4,basis@np.array([.25*info['side'],-.75,-1.]),fade)
            target = px
            target_depth = max(delta[2],np.clip(depth*.90,.84,1.25)+.56)
        ray = np.r_[(target-ks[i,:2,2])/focal,1.]
        out[i] += basis@(ray*target_depth-delta)*strength
    return aligned,out
