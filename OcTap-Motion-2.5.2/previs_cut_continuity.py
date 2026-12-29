"""Trace a known performer up to a cut when the next or previous shot shares the identity."""
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

try:
    from .storage import read_json
    from .previs_presence import observed_boxes
    from .previs_crop_continuity import write_extension
except ImportError:
    from storage import read_json
    from previs_presence import observed_boxes
    from previs_crop_continuity import write_extension


def _seed(gray, box, joints, rivals):
    """Sample texture on confident limbs and torso, outside all competing detections."""
    import cv2
    mask = np.zeros_like(gray)
    good = joints[:, 2] > .48
    inside = ((joints[:, :2] >= box[:2]) & (joints[:, :2] <= box[2:])).all(1)
    good &= inside
    xy = np.rint(joints[:, :2]).astype(int)
    r = max(3, round(.07 * min(box[2]-box[0], box[3]-box[1])))
    for i, j in ((0,1),(0,2),(0,5),(0,6),(5,6),(5,7),(7,9),(6,8),(8,10),
                 (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)):
        if good[i] and good[j]:
            cv2.line(mask, xy[i], xy[j], 255, 2*r)
    for joint in xy[good]:
        cv2.circle(mask, joint, r, 255, -1)
    for rival in rivals:
        if np.isfinite(rival).all():
            rival = np.rint(rival).astype(int)
            cv2.rectangle(mask, rival[:2], rival[2:], 0, -1)
    return cv2.goodFeaturesToTrack(gray, 80, .005, 3, mask=mask)


def _displacements(frames, box, joints, rivals):
    import cv2
    anchor = _seed(frames[0], box, joints, rivals)
    if anchor is None or len(anchor) < 9:
        return None
    old = anchor.copy()
    origin = anchor.copy()
    width = np.ptp(anchor[:, 0], axis=0)
    if np.linalg.norm(width) < 15:
        return None
    shifts = [np.zeros(2)]
    for prev, cur in zip(frames, frames[1:]):
        new, ok, err = cv2.calcOpticalFlowPyrLK(prev, cur, old, None, winSize=(15,15), maxLevel=3)
        if new is None:
            return None
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(cur, prev, new, None, winSize=(15,15), maxLevel=3)
        if back is None:
            return None
        good = (ok[:, 0] > 0) & (ok_back[:, 0] > 0) & (err[:, 0] < 23.)
        good &= np.linalg.norm(back[:,0]-old[:,0], axis=1) < 1.2
        good &= ((new[:,0] >= 2) & (new[:,0] < np.array(cur.shape[::-1])-2)).all(1)
        if good.sum() < 7:
            return None
        transform,inliers = cv2.estimateAffinePartial2D(old[good,0],new[good,0],
                             ransacReprojThreshold=max(2.5,.045*np.linalg.norm(width)))
        if transform is None or not .76 < np.linalg.norm(transform[0,:2]) < 1.32:
            return None
        keep = np.flatnonzero(good)[inliers[:,0].astype(bool)]
        if len(keep) < max(7,.25*len(anchor)):
            return None
        old, origin = new[keep], origin[keep]
        # A few points on a stationary wall or an occluder must not carry an actor.
        if np.linalg.norm(np.ptp(origin[:,0],axis=0)) < .50*np.linalg.norm(width):
            return None
        shifts.append(np.median(old[:,0]-origin[:,0],axis=0))
    return np.asarray(shifts)


def _clothing_displacements(images, box, rivals):
    """Follow one distinctive, connected clothing region through motion blur."""
    import cv2
    h,w = images[0].shape[:2]
    lo = np.clip(np.floor(box[:2]).astype(int),0,[w-1,h-1])
    hi = np.clip(np.ceil(box[2:]).astype(int),0,[w,h])
    wh = hi-lo
    if min(wh)<12:
        return None
    region = np.zeros((h,w),np.uint8)
    region[lo[1]:hi[1],lo[0]:hi[0]] = 1
    for rival in rivals:
        if np.isfinite(rival).all():
            r = np.rint(rival).astype(int)
            cv2.rectangle(region,r[:2],r[2:],0,-1)
    if not region.any():
        return None
    bounds = np.clip(lo-wh//2,0,[w,h]),np.clip(hi+wh//2,0,[w,h])
    backdrop = np.zeros_like(region)
    backdrop[bounds[0][1]:bounds[1][1],bounds[0][0]:bounds[1][0]] = 1
    backdrop[lo[1]:hi[1],lo[0]:hi[0]] = 0
    if backdrop.sum() < .2*region.sum():
        return None
    def codes(image):
        lab = cv2.cvtColor(image,cv2.COLOR_BGR2LAB).astype(np.int32)//16
        return (lab[:,:,0]*16+lab[:,:,1])*16+lab[:,:,2]
    anchor = codes(images[0])
    fg = np.bincount(anchor[region>0],minlength=4096)/region.sum()
    bg = np.bincount(anchor[backdrop>0],minlength=4096)/backdrop.sum()
    characteristic = (fg > .012) & (fg > 5*(bg+.001))
    if not characteristic.any():
        return None
    area = np.prod(wh)
    center = (lo+hi)*.5
    previous = None
    shifts = []
    for i,image in enumerate(images):
        mask = characteristic[anchor if i==0 else codes(image)].astype(np.uint8)
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        # Nearby dark clothing may touch the set or another body for one
        # frame. Restrict the match to the local search around the last patch.
        predicted = (lo+hi)*.5 if i==0 else center
        search_lo = np.maximum(0,np.floor(predicted-.72*wh).astype(int))
        search_hi = np.minimum([w,h],np.ceil(predicted+.72*wh).astype(int))
        mask[:search_lo[1]] = mask[search_hi[1]:] = 0
        mask[:,:search_lo[0]] = mask[:,search_hi[0]:] = 0
        _,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
        matches = []
        for label in range(1,len(stats)):
            x,y,dx,dy,count=stats[label]
            if not .035*area < count < .85*area:
                continue
            dest=centers[label]
            if previous is None:
                if not ((lo<=dest)&(dest<=hi)).all():
                    continue
                covered = np.count_nonzero(region[y:y+dy,x:x+dx] & (labels[y:y+dy,x:x+dx]==label))
                if covered < .82*count:
                    continue
                score = count
            else:
                delta = dest-center
                leaving = ((lo[0] < .025*w and x < .012*w and dest[0] < initial[0]) or
                           (hi[0] > .975*w and x+dx > .988*w and dest[0] > initial[0]))
                if (not (.35 if leaving else .48) < count/previous < 1.88
                        or np.linalg.norm(delta)>.25*np.linalg.norm(wh)
                        or not (.15 if leaving else .36) < count/initial_area < 2.2):
                    continue
                score = -np.linalg.norm(delta)/np.linalg.norm(wh)-.22*abs(np.log(count/previous))
            matches.append((score,label))
        if not matches:
            return None
        _,label = max(matches)
        center = centers[label]
        previous = int(stats[label,-1])
        if not shifts:
            initial = center.copy()
            initial_area = previous
        shifts.append(center-initial)
    return np.asarray(shifts)


def _trace(video, sample_fps, frame_ids, box, joints, rivals, size, cancel):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0:
            return None
        ids = np.floor(frame_ids*fps/sample_fps+.5).astype(int)
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(ids.min()))
        width = min(512,size[0])
        height = round(width*size[1]/size[0])
        frames = {}
        for i in range(int(ids.min()), int(ids.max())+1):
            cancel()
            ok, image = cap.read()
            if not ok:
                return None
            frames[i] = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
    scale = np.array([width,height])/size
    scaled = joints.copy()
    scaled[:,:2] *= scale
    colors = [frames[i] for i in ids]
    box_scaled = box*np.tile(scale,2)
    rivals_scaled = rivals*np.tile(scale,2)
    shifts = _displacements([cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in colors],box_scaled,scaled,rivals_scaled)
    if shifts is None:
        shifts = _clothing_displacements(colors,box_scaled,rivals_scaled)
    if shifts is None:
        return None
    shifts = shifts/scale
    centers = (box[:2]+box[2:])/2 + shifts
    return frame_ids, centers, np.rint(box+np.tile(shifts,(1,2))).astype(int).tolist()


def _joint_sample(results, person, anchor):
    for row in results:
        if row.get('person_id') != person or not row.get('review_data_path'):
            continue
        offset = anchor-row['first']
        path = Path(row['review_data_path'])/'projection-data.npz'
        if -1 <= offset < row['end']-row['first']+1 and path.is_file():
            try:
                with np.load(path,allow_pickle=False) as archive:
                    points = archive['keypoints']
                    if len(points) and points.shape[1:] == (17,3):
                        sample = points[int(np.clip(offset,0,len(points)-1))]
                        if np.isfinite(sample).all():
                            return sample.copy()
            except (OSError,KeyError,ValueError,BadZipFile):
                continue
    return None


def _face_tail(video, actors, person, visible_end, count, fps, width, cancel):
    """A short missing tail may have a surviving face even after both body boxes merge."""
    import cv2
    try:
        from .previs_track_tail import _face_path
        from .previs_layered_scale import _track_evidence
    except ImportError:
        from previs_track_tail import _face_path
        from previs_layered_scale import _track_evidence
    cap = cv2.VideoCapture(str(video))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-fps) > .01 or round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) != width:
            return
    finally:
        cap.release()
    frames = np.arange(max(0,visible_end-round(.36*fps)),visible_end)
    observations = {key:k[frames,1:3] for key,(k,_) in _track_evidence(actors, video.parent, count, fps).items()}
    eyes = observations.pop(person,None)
    if eyes is None:
        return
    center, span = eyes[:,:,:2].mean(1), np.linalg.norm(eyes[:,0,:2]-eyes[:,1,:2],axis=1)
    clear = (eyes[:,:,2].min(1)>.58) & (span>.025*width) & (span<.16*width)
    for other in observations.values():
        clear &= (other[:,:,2].max(1)<.58) | (np.linalg.norm(other[:,:,:2].mean(1)-center,axis=1)>span)
    good = np.flatnonzero(clear)
    if len(good)<3:
        return
    i = good[-1]
    trace = _face_path(video,int(frames[i]),count,eyes[i,:,:2],fps,cancel)
    if trace:
        hits,scale = trace
        if all(t in hits for t in range(visible_end,count)):
            return np.array(sorted(hits)),np.array([hits[t] for t in sorted(hits)])/scale,[int(frames[i]),count]


def refine(data, output, cancel=lambda:None, context_shots=None):
    """Write only to the output tree. Retakes may use unchanged shots as identity context."""
    timeline = {int(s['id']):s for s in (context_shots or [])}
    timeline.update({int(s['id']):s for s in data['shots']})
    fps = data['fps']
    for shot in data['shots']:
        camera = shot.get('unrefined_camera') or shot.get('camera')
        if not shot.get('actors') or not camera:
            continue
        n = shot['end']-shot['first']
        neighbors = [timeline.get(int(shot['id'])+side,{}) for side in (-1,1)]
        identities = [{str(a.get('color_id','0')) for a in near.get('actors',())} for near in neighbors]
        folder = Path(camera).parent.parent
        man = read_json(folder/'people.json',{}) or {}
        tracks = {t['id']:t for t in man.get('tracks',())}
        results = (read_json(folder/'people-result.json',{}) or {}).get('results',[])
        video = folder/'input.mp4'
        for actor in shot['actors']:
            cancel()
            who = str(actor.get('color_id','0'))
            origin = actor.get('source_person_ids',[])
            presence = actor.get('presence',{})
            if (len(origin)!=1 or origin[0] not in tracks or not video.is_file() or
                    actor.get('schematic') or actor.get('support') or 'cut_continuity' in presence):
                continue
            with np.load(actor['data'],allow_pickle=False) as pose:
                ix = pose['indices']
            if not len(ix) or not np.all(np.diff(ix)==1):
                continue
            visible = presence.get('visible_range',[int(ix[0]),int(ix[-1])+1])
            paths = []
            # A matching palette ID is only a reason to inspect these pixels.
            # Keep late entrances, actual exits and untraceable occlusions unchanged.
            for edge,anchor,limit in zip(identities,(visible[0],visible[1]-1),(0,n-1)):
                if who in ('','0') or who not in edge or not 0 < abs(limit-anchor) <= .50*fps or anchor not in ix:
                    continue
                rate = man['fps']
                step = int(np.sign(limit-anchor))
                # At differing detector/output rates, the boundary pose may be
                # padded or too cropped. Start on a measured nearby pose.
                for start in (anchor,anchor-step,anchor-2*step):
                    if start not in ix:
                        continue
                    ids = np.arange(start,limit+step,step)
                    t = int(np.floor(start*rate/fps+.5))
                    joints = _joint_sample(results, origin[0], t)
                    if joints is None:
                        continue
                    boxes = {k:observed_boxes(track,np.array([start]),rate,fps)[0] for k,track in tracks.items()}
                    box = boxes.pop(origin[0])
                    if not np.isfinite(box).all():
                        continue
                    found = _trace(video,fps,ids,box,joints,np.array(list(boxes.values())).reshape(-1,4),
                                   np.array([man['width'],man['height']]),cancel)
                    if found is not None:
                        paths.append(found)
                        break
            if (not paths and actor.get('raw_segments') and len(tracks[origin[0]]['runs'])>1
                    and 2 <= n-visible[1] <= .50*fps and visible[1] == ix[-1]+1
                    and sum(a['id']==actor['id'] for a in shot['actors']) == 1):
                found = _face_tail(video,shot['actors'],origin[0],visible[1],n,fps,man['width'],cancel)
                if found is not None and found[0][0] in ix:
                    paths.append(found)
            if paths:
                write_extension(actor,shot,output,paths,visible,'cut_continuity')
    return data
