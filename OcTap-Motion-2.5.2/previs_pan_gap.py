"""Verify a short empty interval during a fast pan between two identified actors."""
import json
from itertools import permutations

import numpy as np


def _gap(actors, routes, fps):
    """Find one isolated interior gap. Never bridge owners or inferred contact."""
    if len(actors) != len(routes) or len({str(a['id']) for a in actors}) != 2:
        return
    matches = []
    spans = []
    for actor, (_, lo, hi, _) in zip(actors, routes):
        if not isinstance(actor.get('presence',{}), dict):
            return
        a,b = actor.get('presence',{}).get('visible_range',(lo,hi))
        inferred = actor.get('inferred_partner_range') or (lo,hi)
        spans.append((min(a,lo,inferred[0]),max(b,hi,inferred[1])))
    for i, j in permutations(range(len(routes)), 2):
        _, lo, end, _ = routes[i]
        _, start, hi, _ = routes[j]
        if (not 3 <= start-end <= .38*fps or min(end-lo, hi-start) < .45*fps
                or str(actors[i]['id']) == str(actors[j]['id'])
                or any(actors[k].get(flag) for k in (i,j) for flag in (
                    'held_props', 'contact_group', 'support_prop', 'role_type', 'passenger_exit',
                    'presence', 'inferred_partner_range', 'seat_event', 'support', 'hand_supports',
                    'track_handoffs', 'schematic', 'continuity_subject', 'complete_partial'))
                or any(k not in (i,j) and left < start+4 and right > end-5
                       for k, (left,right) in enumerate(spans))):
            continue
        matches.append((i,j))
    if len(matches) == 1:
        return matches[0]


def _region_shift(a,b):
    import cv2
    h,w = a.shape
    x,y = round(.38*w),round(.21*h)
    pad = cv2.copyMakeBorder(b,y,y,x,x,cv2.BORDER_REPLICATE)
    matches = cv2.matchTemplate(pad,a,cv2.TM_CCOEFF_NORMED)
    _,score,_,at = cv2.minMaxLoc(matches)
    return np.array(at)-[x,y],score


def _shift(a,b):
    """Reject cuts, reversing pans and inconsistent motion across the frame."""
    h,w = a.shape
    if min(a.std(),b.std()) < 7.:
        return
    u,qa = _region_shift(a,b)
    v,qb = _region_shift(b,a)
    upper,qt = _region_shift(a[:round(.53*h)],b[:round(.53*h)])
    if (min(qa,qb)<.67 or qt<.53 or np.linalg.norm(u+v)>.035*w
            or abs(u[0]-upper[0])>.05*w or abs(u[1])>.32*h
            or u[0]<-.018*w or u[0]>.36*w):
        return
    return (u-v)*.5


def _patch(anchor, image, box, shift):
    """Both the head and upper trunk must be supported in the clipped overlap."""
    import cv2
    h,w = image.shape
    x,y,r,b = box
    tw,th = r-x,b-y
    confidence = []
    for x0,y0,x1,y1 in ((x+.15*tw,y-.05*th,r+.14*tw,y+.35*th),
                        (x,y+.23*th,r+.12*tw,y+.72*th)):
        start = np.ceil(np.maximum([x0,y0],np.maximum([0,0],-shift)+3)).astype(int)
        end = np.floor(np.minimum([x1,y1],np.minimum([w,h],[w,h]-shift)-3)).astype(int)
        if (end-start < [.32*tw,.20*th]).any():
            return
        u,v = start
        patch = anchor[v:end[1],u:end[0]]
        if patch.std() < 10.:
            return
        i,j = np.rint(start+shift).astype(int)
        a,b = max(0,i-round(.04*w)),max(0,j-round(.10*h))
        sample = image[b:j+patch.shape[0]+round(.1*h),a:i+patch.shape[1]+round(.04*w)]
        quality = cv2.matchTemplate(sample,patch,cv2.TM_CCOEFF_NORMED)
        if quality[j-b,i-a] < .54:
            return
        confidence.append(float(quality.max()))
    if min(confidence) >= .68 and max(confidence) >= .83:
        return confidence


def _local_departure(frames, points, global_shift):
    """Confirm two outgoing texture patches without authorizing any early exit."""
    import cv2
    h,w = frames[0].shape
    r = round(.06*w)
    if not np.isfinite(points).all() or np.linalg.norm(points[0]-points[1]) < 2*r:
        return False
    delta = []
    for x,y in np.rint(points).astype(int):
        if min(x,y,w-x,h-y) <= r:
            return False
        chip = frames[0][y-r:y+r,x-r:x+r]
        if chip.std() < 10.:
            return False
        def match(image, patch):
            response = cv2.matchTemplate(image,patch,cv2.TM_CCOEFF_NORMED)
            _,score,_,at = cv2.minMaxLoc(response)
            return score,np.array(at)
        score,at = match(frames[1],chip)
        u,v = at
        back,origin = match(frames[0],frames[1][v:v+2*r,u:u+2*r])
        step = at-[x-r,y-r]
        if (min(score,back) < .88 or np.linalg.norm(origin-[x-r,y-r]) > .012*w
                or np.linalg.norm(step-global_shift) > .035*w):
            return False
        delta.append(step)
    return np.linalg.norm(delta[0]-delta[1]) <= .03*w


def _bounds(frames, outboxes, incoming, fps, *, entry_only=None):
    # In this local buffer the first three exposures are measured outgoing
    # boxes. The fourth is the one padded sample, the last the incoming anchor.
    h,w = frames[0].shape
    if (not np.isfinite(outboxes).all() or not np.isfinite(incoming).all()
            or min(np.diff(outboxes[:,0])) < .055*w or outboxes[-1,2] < .96*w
            or outboxes[-1,0] < .5*w or not .10*w < incoming[0] < .48*w
            or incoming[2] > .80*w or incoming[2]-incoming[0] < .15*w
            or incoming[3]-incoming[1] < .54*h):
        return
    step = [_shift(a,b) for a,b in zip(frames,frames[1:])]
    if any(x is None for x in step):
        return
    offset = np.vstack((np.zeros(2),np.cumsum(step,axis=0)))
    if (offset[-1,0] < .78*w or abs(offset[-1,1]) > .45*offset[-1,0]
            or min(offset[3,0]-offset[:2,0]+outboxes[:2,0]) < .96*w
            or (entry_only is None and max(offset[3,0]-offset[:2,0]+outboxes[:2,0]) < 1.01*w)):
        return
    if entry_only is not None and not _local_departure(frames,entry_only,step[0]):
        return
    # A clipped last hit cannot justify removing any measured sample.
    # Locate the new actor independently, looking back only to the edge.
    rows = []
    for i in range(len(frames)-2,3,-1):
        delta = offset[i]-offset[-1]
        if incoming[2]+delta[0] <= .025*w:
            if (2 <= len(rows) <= round(.18*fps) and rows[-1][0][0] < -.18*w
                    and rows[-1][0][0]+incoming[0] <= .04*w):
                return rows
            return
        support = _patch(frames[-1],frames[i],incoming,delta)
        if support is None:
            return
        rows.append((delta,support))


def _run(track, field, tick):
    matching = [r for r in track['runs'] if r[field]==tick]
    if len(matching)!=1:
        return
    r = matching[0]
    sl = slice(-3,None) if field=='end' else slice(None,3)
    if len(r['boxes'])>=3 and all(r['observed'][sl]) and len(r['observed'][sl])==3:
        return np.array(r['boxes'][sl],float)


def _projected(archive, camera, rows, offset, fps):
    """A depth or camera failure must not freeze a new segment in place."""
    if not np.array_equal(archive['indices'][:len(rows)], rows[::-1]):
        return False
    with np.load(camera, allow_pickle=False) as cam:
        c = cam['camera_to_world'][rows]
        k = cam['intrinsics_frames'][rows] if 'intrinsics_frames' in cam else np.broadcast_to(
            cam['intrinsics'], (len(rows), 3, 3))
    for key in ('root_positions','block_root_positions'):
        if key not in archive:
            continue
        roots = archive[key][:len(rows)][::-1]
        if (not np.isfinite(roots).all() or np.max(np.linalg.norm(np.diff(roots,axis=0),axis=1))*fps > 4.
                or np.max(np.linalg.norm(roots-roots[0],axis=1))>.25):
            return False
        local = np.einsum('tji,tj->ti',c[:,:3,:3],roots-c[:,:3,3])*[1.,-1.,-1.]
        if not np.isfinite(local).all() or min(local[:,2]) <= 0:
            return False
        px = local[:,:2]/local[:,2,None]*k[:,[0,1],[0,1]]+k[:,:2,2]
        if not np.isfinite(px).all() or np.max(np.abs(px-px[0]-offset)) > 1.:
            return False
    return 'root_positions' in archive


def recover(shot, actors, routes, folder, manifest, output, fps, cancel):
    """Called only within the existing single-shot REFERENCE relink transaction."""
    if __package__:
        from .previs_crop_continuity import write_extension
    else:
        from previs_crop_continuity import write_extension
    if (not 12 <= fps <= 60 or not shot.get('camera') or manifest.get('cut_frames')
            or manifest.get('contact_groups') or any(shot.get(k) for k in
            ('contact_groups','held_props','cutaway_gaps','cut_frames','insert','detail','continuity_fragments'))):
        return
    pair = _gap(actors,routes,fps)
    if not pair:
        return
    import cv2
    i,j = pair
    _,lo,end,_ = routes[i]
    _,start,hi,_ = routes[j]
    outgoing, entering = actors[i], actors[j]
    if not np.array_equal(manifest.get('decoded_source_frames', ()), np.arange(shot['end']-shot['first'])):
        return
    hits = json.loads((folder/'people-detections.json').read_bytes())
    if (len(hits)!=shot['end']-shot['first'] or any(hits[end-1:start])
            or any(len(hits[t])!=1 for t in (end-4,end-3,end-2,start,start+1,start+2))):
        return
    observed = []
    entry_only = None
    for actor,field,tick in ((outgoing,'end',end-1),(entering,'first',start)):
        found = []
        for track in manifest['tracks']:
            if str(track['id']) not in actor['source_person_ids']:
                continue
            boxes = _run(track,field,tick)
            if boxes is not None:
                found.append((track,boxes))
        if len(found)!=1:
            return
        track,boxes = found[0]
        with np.load(track['pose_observations'],allow_pickle=False) as z:
            visible = [tick-3,tick-2] if field=='end' else [tick,tick+1]
            points = z['keypoints']
            if (not z['measured_joints'][visible,0].all() or not np.isfinite(points[visible,0]).all()
                    or not np.array_equal(z['decoded_source_frames'][visible],visible)):
                return
            if not (points[visible,0,2]>.64).all():
                # A blurred departure must not trim the previous actor. An
                # independently supported entry can still be recovered.
                joints = [0,5,6,11,12]
                anchor = visible[0]
                if (field != 'end' or not z['measured_joints'][anchor,joints].all()
                        or not (points[anchor,joints,2]>.8).all()):
                    return
                entry_only = np.array([points[anchor,0,:2],points[anchor,[11,12],:2].mean(0)])
        observed.append(boxes)
    a,enter = observed[0].copy(),observed[1].copy()
    width,height = manifest['width'],manifest['height']
    if min(width,height) < 120:
        return
    m = min(width,480)
    size = m,round(height*m/width)
    scale = np.array(size)/[width,height]
    sign = 1 if a[-1,0] > .5*width else -1
    if sign<0:
        a[:,[0,2]] = width-a[:,[2,0]]
        enter[:,[0,2]] = width-enter[:,[2,0]]
        if entry_only is not None:
            entry_only[:,0] = width-1-entry_only[:,0]
    if entry_only is not None:
        entry_only *= scale
    if not np.isfinite(enter).all() or min(np.diff(enter[:,0])) < .012*width:
        return
    b = enter[0]
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    frames = []
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,end-4):
            return
        for t in range(end-4,start+1):
            cancel()
            ok,im = cap.read()
            if not ok or im.shape[:2]!=(height,width):
                return
            gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            frames.append(cv2.resize(gray[:,::sign],size,interpolation=cv2.INTER_AREA))
        plan = _bounds(frames,a*np.tile(scale,2),b*np.tile(scale,2),fps,entry_only=entry_only)
    except cv2.error:
        return
    finally:
        cap.release()
    if not plan:
        return
    offset = np.vstack((np.zeros(2),[d for d,_ in plan]))/scale*[sign,1.]
    rows = start-np.arange(len(offset))
    witness = dict(source=outgoing['data'],previous_range=[lo,end],observed_end=end-1)
    # Work on a private descriptor until both visibility decisions and
    # the new camera-relative samples are available.
    candidate = dict(entering,presence={})
    bounds = (np.tile(offset,(1,2))+observed[1][0]).tolist()
    write_extension(candidate,shot,output,[(rows,offset,bounds)],[start,hi],'pan_entry')
    if not candidate.get('presence',{}).get('pan_entry'):
        return
    with np.load(candidate['data'],allow_pickle=False) as archive:
        if not _projected(archive,shot['camera'],rows,offset,fps):
            return
    candidate['continuity_inferred'] = sorted(set(candidate.get('continuity_inferred',())).union(rows[1:].tolist()))
    cancel()
    if entry_only is None:
        outgoing['presence'] = dict(visible_range=[lo,end-1],pan_exit=witness)
    entering.update(candidate)
    return dict(outgoing=outgoing['id'],entering=entering['id'],previous_end=end,end=end-int(entry_only is None),
                previous_start=start,start=int(rows[-1]),support=[p for _,p in plan])
