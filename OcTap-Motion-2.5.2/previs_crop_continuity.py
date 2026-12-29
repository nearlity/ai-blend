"""Recover short shot-edge gaps of a cropped performer using continuous image evidence."""
from pathlib import Path

import numpy as np


def _regions(gray):
    import cv2
    h, w = gray.shape
    # A dark, compact silhouette meeting the top crop, against a brighter shot.
    # Revalidate its texture on every pair of frames before extending an actor.
    limit = min(65., np.percentile(gray, 65) * .43)
    mask = cv2.morphologyEx((gray <= limit).astype('uint8'), cv2.MORPH_CLOSE,
                            np.ones((3, 3), 'uint8'))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    for label, (x, y, dx, dy, area) in enumerate(stats[1:], 1):
        if (y <= .035*h and .10*w <= dx < .64*w and .20*h <= dy < .83*h
                and area > max(.42*dx*dy, .02*gray.size)):
            yield centers[label], np.array([x,y,x+dx,y+dy]), area, (labels == label).astype('uint8')


def _follows(before, after, old, new):
    import cv2
    center, box, area, mask = old
    other, _, new_area, new_mask = new
    if not .58 < new_area/area < 1.65 or np.linalg.norm(other-center) > .13*before.shape[1]:
        return False
    kernel = np.ones((5, 5), 'uint8')
    corners = cv2.goodFeaturesToTrack(before, 90, .004, 3, mask=cv2.dilate(mask,kernel))
    if corners is None or len(corners) < 8:
        return False
    points, ok, _ = cv2.calcOpticalFlowPyrLK(before,after,corners,None,winSize=(15,15),maxLevel=2)
    if points is None:
        return False
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(after,before,points,None,winSize=(15,15),maxLevel=2)
    if back is None:
        return False
    keep = ((ok[:,0] > 0) & (back_ok[:,0] > 0) &
            (np.linalg.norm(back[:,0]-corners[:,0],axis=1) < 1.2))
    xy = np.rint(points[:,0]).astype(int)
    h, w = after.shape
    keep &= (xy[:,0] >= 0) & (xy[:,0] < w) & (xy[:,1] >= 0) & (xy[:,1] < h)
    ids = np.flatnonzero(keep)
    ids = ids[cv2.dilate(new_mask,kernel)[xy[ids,1],xy[ids,0]] > 0]
    if len(ids) < 8:
        return False
    shift = points[ids,0]-corners[ids,0]
    motion = np.median(shift,axis=0)
    inliers = np.linalg.norm(shift-motion,axis=1) < max(3.5,.035*(box[2]-box[0]))
    return inliers.sum() >= max(8,.32*len(corners)) and np.linalg.norm(motion-(other-center)) < .065*w


def _trace(video, anchor, end, box, rival_x, fps, size, cancel):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            return None
        first, last = sorted((anchor,end))
        rate = cap.get(cv2.CAP_PROP_FPS)
        rows = np.rint(np.arange(first,last+1)*rate/fps).astype(int)
        if rate <= 0 or np.any(np.diff(rows) < 0):
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(rows[0]))
        frames = {}
        sw = min(size[0],320)
        sh = round(size[1]*sw/size[0])
        for frame in range(int(rows[0]),int(rows[-1])+1):
            cancel()
            ok, image = cap.read()
            if not ok:
                return None
            frames[frame] = cv2.cvtColor(cv2.resize(image,(sw,sh),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    scale = np.array([sw/size[0],sh/size[1]])
    sequence = [frames[i] for i in rows]
    if anchor > end:
        sequence.reverse()
    box = box*np.tile(scale,2)
    rival_x *= scale[0]
    side = np.sign((box[0]+box[2])*.5-rival_x)
    candidates = [region for region in _regions(sequence[0])
                  if box[0] <= region[0][0] <= box[2] and (region[0][0]-rival_x)*side > .18*sw]
    if len(candidates) != 1:
        return None
    region = candidates[0]
    anchored_width = region[1][2]-region[1][0]
    def center(region):
        xy, rect, _, _ = region
        xy = xy.copy()
        # The visible centroid drifts toward the border as a head is cropped.
        if rect[2] >= sw-1:
            xy[0] = max(xy[0], rect[0]+anchored_width*.5)
        elif rect[0] < 1:
            xy[0] = min(xy[0], rect[2]-anchored_width*.5)
        return xy/scale
    centers = [center(region)]
    bounds = [region[1]/np.tile(scale,2)]
    for before, after in zip(sequence,sequence[1:]):
        cancel()
        adjacent = sorted(_regions(after), key=lambda row:np.linalg.norm(row[0]-region[0]))
        if not adjacent or not _follows(before,after,region,adjacent[0]):
            break
        region = adjacent[0]
        centers.append(center(region))
        bounds.append(region[1]/np.tile(scale,2))
    if len(centers) < 3:
        return None
    return np.asarray(centers), np.rint(bounds).astype(int).tolist()


def _measured_edges(track, visible, fps, size, count):
    records, paths = [], []
    for edge in track.get('edge_observations', ()):
        ticks = np.asarray(edge['frames'], int)
        if len(ticks) < 2:
            continue
        step = 1 if ticks[-1] > ticks[0] else -1
        at = visible[0] if step < 0 else visible[1]-1
        rate = track['fps']
        if abs(ticks[0]*fps/rate-at)>1.01:
            continue
        end = int(np.clip(np.ceil(ticks[-1]*fps/rate) if step<0 else np.floor(ticks[-1]*fps/rate),0,count-1))
        rows = np.arange(at,end+step,step)
        if len(rows)<2:
            continue
        scale = np.asarray(size)/edge['size']
        order = np.argsort(ticks)
        def sample(values, factor):
            values = np.asarray(values)[order]*factor
            return np.stack([np.interp(rows*rate/fps,ticks[order],col) for col in values.T],axis=-1)
        centers=sample(edge['centers'],scale)
        bounds=sample(edge['contours'],np.tile(scale,2)).round(1).tolist()
        paths.append((rows,centers,bounds))
        for hit in edge['detections']:
            records.append(dict(source_tick=hit['frame'],source_rate=rate,
                box=(np.asarray(hit['box'])*np.tile(scale,2)).round(2).tolist(),
                confidence=hit['confidence'],contour_iou=hit['contour_iou'],method=hit['method']))
    return paths,records


def extend(actor, shot, folder, data, tracks, output, cancel, partner=None):
    presence = actor.get('presence',{})
    if presence.get('cropped_edges'):
        return
    n = shot['end']-shot['first']
    if presence.get('visible_range') == [0,n]:
        return
    a_ids = actor.get('source_person_ids',[])
    if len(a_ids)!=1 or a_ids[0] not in tracks:return
    if any(a is not actor and (a['id']==actor['id'] or a_ids[0] in a.get('source_person_ids',()))
           for a in shot['actors']):
        return
    track=tracks[a_ids[0]]
    visible=presence.get('visible_range')
    if track.get('edge_observations') and not visible:
        with np.load(actor['data'],allow_pickle=False) as pose:
            indices=pose['indices']
            if not len(indices):return
            visible=[int(indices[0]),int(indices[-1])+1]
    measured,records=([],[])
    if track.get('edge_observations'):
        measured,records=_measured_edges(track,visible,data['fps'],(data['width'],data['height']),n)
    if partner is None and len(shot['actors'])!=2:
        if measured:
            write_extension(actor,shot,output,measured,visible,'cropped_edges')
            if actor.get('presence',{}).get('cropped_edges'):
                actor['presence']['cropped_edges']['source_detections']=records
        return
    other = partner if partner is not None else next(a for a in shot['actors'] if a is not actor)
    b_ids = other.get('source_person_ids',[])
    if len(b_ids)!=1 or b_ids[0] not in tracks:
        return
    try:
        from .previs_presence import observed_boxes
    except ImportError:
        from previs_presence import observed_boxes
    fps = data['fps']
    track = tracks[a_ids[0]]
    if len(track['runs']) != 1 or n < fps:
        return
    rate = track['fps']
    all_frames = np.arange(n)
    boxes = observed_boxes(track,all_frames,rate,fps)
    rivals = observed_boxes(tracks[b_ids[0]],all_frames,rate,fps)
    known = np.flatnonzero(np.isfinite(boxes[:,0]))
    if len(known) < .65*n:
        return
    visible = actor.get('presence',{}).get('visible_range',[int(known[0]),int(known[-1]+1)])
    size = (data['width'],data['height'])
    w,h = size
    paths = []
    for step, anchor, limit in ((-1,visible[0],0),(1,visible[1]-1,n-1)):
        if not 1 <= abs(limit-anchor) <= .65*fps or not 0 <= anchor < n:
            continue
        b = boxes[anchor]
        if not (b[1]<.045*h and b[2]-b[0]>.30*w and b[3]-b[1]>.45*h
                and (b[0]<.07*w or b[2]>.93*w)):
            continue
        rival = rivals[max(0,anchor-round(.24*fps)):min(n,anchor+round(.24*fps)+1)]
        rival = rival[np.isfinite(rival[:,0])]
        if len(rival)<3 or np.median(rival[:,3]-rival[:,1])<.40*h:
            continue
        rival_x = np.median((rival[:,0]+rival[:,2])*.5)
        found = _trace(Path(folder)/'input.mp4',anchor,limit,b,rival_x,fps,size,cancel)
        if found is not None:
            centers,bounds = found
            paths.append((anchor+step*np.arange(len(centers)),centers,bounds))
    for edge in measured:
        if not any(p[0][0]==edge[0][0] for p in paths):
            paths.append(edge)
    if not paths:
        return
    write_extension(actor, shot, output, paths, visible, 'cropped_edges')
    if records and actor.get('presence',{}).get('cropped_edges'):
        actor['presence']['cropped_edges']['source_detections']=records


def write_extension(actor, shot, output, paths, visible, reason):
    source = Path(actor['data'])
    n = shot['end'] - shot['first']
    with np.load(source,allow_pickle=False) as archive:
        ix = archive['indices']
        if not np.all(np.diff(ix)==1) or any(rows[0] not in ix for rows,_,_ in paths):
            return
        first = min(int(ix[0]),*(int(rows.min()) for rows,_,_ in paths))
        last = max(int(ix[-1]),*(int(rows.max()) for rows,_,_ in paths))
        ids = np.arange(first,last+1,dtype=ix.dtype)
        lookup = np.clip(ids-ix[0],0,len(ix)-1)
        pose = {k:(v[lookup] if v.ndim and len(v)==len(ix) else v) for k,v in archive.items()}
        pose['indices'] = ids
    with np.load(shot['camera'],allow_pickle=False) as archive:
        cameras = archive['camera_to_world']
        K = archive['intrinsics_frames'] if 'intrinsics_frames' in archive else np.broadcast_to(archive['intrinsics'],(n,3,3))
    for rows,centers,_ in paths:
        # Resampling can include one padded sample after the final detector hit.
        # Use its stored transform as the join so the new motion has no one-frame jump.
        inside = np.flatnonzero((rows >= ix[0]) & (rows <= ix[-1]))
        rows, centers = rows[inside[-1]:], centers[inside[-1]:]
        basis = cameras[rows,:3,:3] @ np.diag([1.,-1.,-1.])
        for key in ('root_positions','block_root_positions'):
            if key not in pose:
                continue
            values = pose[key]
            point = basis[0].T @ (values[rows[0]-first]-cameras[rows[0],:3,3])
            if point[2] <= 0:
                continue
            px = point[:2]/point[2]*K[rows[0],[0,1],[0,1]]+K[rows[0],:2,2] + centers-centers[0]
            rays = (px-K[rows,:2,2])/K[rows][:,[0,1],[0,1]]
            predicted = cameras[rows,:3,3]+np.einsum('tij,tj->ti',basis,np.c_[rays,np.ones(len(rows))]*point[2])
            added = (rows < ix[0]) | (rows > ix[-1])
            values[rows[added]-first] = predicted[added]
    name = source.name
    if reason == 'cut_continuity':
        # Older results can give several actors a file with the same basename.
        slot = next(i for i,entry in enumerate(shot['actors']) if entry is actor)
        name = f'{slot+1}-{name}'
    dest = Path(output)/f"shot-{int(shot['id']):02d}"/reason.replace('_','-')/name
    if dest.resolve()==source.resolve():
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,**pose)
    actor['data'] = str(dest)
    presence = actor.setdefault('presence',{})
    presence['visible_range'] = [min(visible[0],*(int(r.min()) for r,_,_ in paths)),
                                 max(visible[1],*(int(r.max()+1) for r,_,_ in paths))]
    presence[reason] = {'source':str(source),'previous_range':visible,
        'observations':[{'frames':rows.tolist(),'bounds':bounds} for rows,_,bounds in paths]}
