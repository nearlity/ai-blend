"""Recover a short detector dropout at a cut using the visible torso itself."""
from pathlib import Path

import numpy as np

try:
    from .previs_crop_continuity import write_extension
    from .previs_presence import observed_boxes
    from .storage import read_json
except ImportError:
    from previs_crop_continuity import write_extension
    from previs_presence import observed_boxes
    from storage import read_json


def _trace(images, box, rivals, cancel):
    """Track each step bidirectionally, then test the fixed unmodified template."""
    import cv2
    size = box[2:] - box[:2]
    lo, hi = np.rint([box[:2] + size*[.19,.07], box[2:] - size*[.19,.32]]).astype(int)
    edge = images[2]
    shape = np.array(edge.shape[::-1])
    if np.min(hi-lo) < 12 or np.any(box[:2] < 3) or np.any(box[2:] > shape-3):
        return
    template = edge[lo[1]:hi[1], lo[0]:hi[0]]
    if template.std() < 12:
        return
    mask = np.zeros_like(edge)
    mask[lo[1]:hi[1], lo[0]:hi[0]] = 255
    motion = cv2.dilate(np.uint8(cv2.absdiff(edge,images[0]) >= 6)*255, np.ones((3,3),np.uint8))
    shifts = [np.zeros(2)]
    scores, counts = [], []
    options = dict(winSize=(13,13), maxLevel=2)
    for i,(old,new) in enumerate(zip(images[2:],images[3:])):
        cancel()
        support = np.roll(mask & motion, np.rint(shifts[-1][::-1]).astype(int), axis=(0,1))
        pts = cv2.goodFeaturesToTrack(old,80,.003,2.25,mask=support)
        if pts is None or len(pts) < 9:
            return
        dst,ok,err = cv2.calcOpticalFlowPyrLK(old,new,pts,None,**options)
        if dst is None:
            return
        back,valid,_ = cv2.calcOpticalFlowPyrLK(new,old,dst,None,**options)
        if back is None:
            return
        good = ((ok[:,0]>0) & (valid[:,0]>0) & (err[:,0]<25)
                & (np.linalg.norm(pts[:,0]-back[:,0],axis=1)<1.))
        if good.sum() < 9:
            return
        offsets = dst[good,0] - pts[good,0]
        step = np.median(offsets,axis=0)
        keep = np.linalg.norm(offsets-step,axis=1) < 2.3
        if (keep.sum() < max(9,.50*len(pts)) or np.any(np.ptp(pts[good,0][keep],axis=0)<.22*size)
                or np.linalg.norm(step) > .18*size[1]):
            return
        path = shifts[-1]+step
        if np.any(box[:2]+path<3) or np.any(box[2:]+path>shape-3):
            return
        # A different visible person's box must not own the tracked patch.
        for other in rivals:
            bounds = other[i+1]
            if np.all(np.isfinite(bounds)):
                overlap = np.minimum(hi+path,bounds[2:]) - np.maximum(lo+path,bounds[:2])
                if np.prod(np.maximum(0,overlap)) > .18*np.prod(hi-lo):
                    return
        patch = cv2.getRectSubPix(new,tuple(map(int,hi-lo)),tuple(map(float,.5*(lo+hi-1)+path)))
        score = float(cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED).item())
        if not .75 <= score <= 1.00001:
            return
        shifts.append(path)
        scores.append(score)
        counts.append(int(keep.sum()))
    if not scores:
        return
    return np.array(shifts), dict(min_match=min(scores), min_inliers=min(counts))


def recover(shot, folder, data, output, cancel):
    if (data.get('people_focus')!='ALL' or data.get('motion_profile')!='SIMPLIFIED'
            or data.get('block_model')!='REFERENCE' or any(data.get('cast_signature',()))
            or len(shot['actors'])<2 or shot.get('contact_groups') or shot.get('detail_kind')):
        return
    import cv2
    n, fps = shot['end']-shot['first'], data['fps']
    folder = Path(folder)
    manifest = read_json(folder/'people.json',{}) or {}
    if (manifest.get('width'),manifest.get('height')) != (data['width'],data['height']):
        return
    tracks = {t['id']:t for t in manifest.get('tracks',())}
    for actor in shot['actors']:
        cancel()
        ids = actor.get('source_person_ids',())
        if (len(ids)!=1 or ids[0] not in tracks or not actor.get('raw')
                or actor.get('kind') not in ('BASE_1','BASE_2')
                or any(actor.get(k) for k in ('presence','raw_segments','support','schematic','complete_partial'))
                or any(b is not actor and b['id']==actor['id'] for b in shot['actors'])):
            continue
        track = tracks[ids[0]]
        if len(track['runs'])!=1 or track.get('role_type') or track.get('edge_observations'):
            continue
        with np.load(actor['data'],allow_pickle=False) as archive:
            ix = archive['indices']
            root = archive['root_positions'][-1]
        if len(ix)<max(6,fps) or not np.all(np.diff(ix)==1) or not 1<=n-1-ix[-1]<=.24*fps:
            continue
        edge = int(ix[-1])
        times = np.arange(edge-2,n)
        boxes = observed_boxes(track,times,manifest['fps'],fps)
        recent = observed_boxes(track,np.arange(edge-6,edge+1),manifest['fps'],fps)
        if (not np.isfinite(boxes[2]).all() or np.isfinite(boxes[3:]).any()
                or np.isfinite(recent[:,0]).sum()<5):
            continue
        with np.load(shot['camera'],allow_pickle=False) as camera:
            view = camera['camera_to_world'][edge]
            lens = camera['intrinsics_frames'][edge] if 'intrinsics_frames' in camera else camera['intrinsics']
        point = (root-view[:3,3]) @ view[:3,:3] * [1.,-1.,-1.]
        if not point[2] > .2:
            continue
        projected = (lens @ point)[:2]/point[2]
        if not (np.all(projected>=boxes[2,:2]) and np.all(projected<=boxes[2,2:])):
            continue
        size = np.array([data['width'],data['height']])
        scale = min(1.,768/size[0])
        box = boxes[2]*scale
        if not max(.17*size[1]*scale,32) < box[3]-box[1] < .82*size[1]*scale:
            continue
        rivals = [observed_boxes(other,times[2:],manifest['fps'],fps)*scale
                  for other in tracks.values() if other is not track]
        cap = cv2.VideoCapture(str(folder/'input.mp4'))
        try:
            if not abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.05 or not cap.set(cv2.CAP_PROP_POS_FRAMES,edge-2):
                continue
            images = []
            for _ in times:
                cancel()
                ok, image = cap.read()
                if not ok or image.shape[:2]!=tuple(size[::-1]):
                    break
                gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                images.append(cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA))
        finally:
            cap.release()
        if len(images)!=len(times):
            continue
        try:
            result = _trace(images,box,rivals,cancel)
        except cv2.error:
            continue
        if result is None:
            continue
        change, report = result
        bounds = boxes[2] + np.tile(change/scale,(1,2))
        centers = (bounds[:,:2]+bounds[:,2:])*.5
        path = (times[2:],centers,bounds.tolist())
        write_extension(actor,shot,output,[path],[int(ix[0]),edge+1],'interior_tail')
        if actor.get('presence',{}).get('interior_tail'):
            actor['presence']['interior_tail'].update(report)
