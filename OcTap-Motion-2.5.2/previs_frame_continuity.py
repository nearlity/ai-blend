"""Resolve partial observations before baking, retaining the tracked source and camera clock."""
from pathlib import Path
import json
import numpy as np


def _read(path, default):
    return json.loads(path.read_bytes()) if path.is_file() else default


def _sample(path, ticks):
    with np.load(path) as f:
        x = f['keypoints']
    return x[np.minimum(ticks, len(x)-1)]


def _source_ticks(manifest, n, fps):
    # A detector tick and a decoded frame can have different exposure clocks.
    expected = np.arange(n)*float(manifest.get('fps',30))/fps
    ticks = np.floor(expected+.5).astype(int)
    decoded = np.asarray(manifest.get('decoded_source_frames',()))
    if decoded.ndim == 1 and len(decoded) and not np.any(np.diff(decoded)<0):
        lo = np.searchsorted(decoded,np.arange(n))
        hi = np.searchsorted(decoded,np.arange(n),side='right')
        ticks = np.where(lo<hi,np.minimum(np.maximum(lo,ticks),hi-1),ticks)
    return ticks


def _observations(folder, actors, n, fps):
    if __package__:
        from .previs_source_joints import inferred_partner_slice
    else:
        from previs_source_joints import inferred_partner_slice
    manifest = _read(folder/'people.json', {})
    ticks = _source_ticks(manifest,n,fps)
    tracks = {str(t['id']): t['runs'] for t in manifest.get('tracks', ())}
    subjects = []
    for index, actor in enumerate(actors):
        if not actor.get('source_person_ids') or actor.get('presence') or actor.get('role_type'):
            continue
        with np.load(actor['data']) as pose:
            ids = pose['indices']
        if not len(ids) or ids[0] < 0 or ids[-1] >= n or np.any(np.diff(ids)!=1):
            continue
        body = np.zeros((n,17,3))
        boxes = np.zeros((n,4))
        for person in actor['source_person_ids']:
            path = folder/f'person-{person}-source-pose.npz'
            if not path.exists():
                continue
            points = _sample(path,ticks)
            for run in tracks.get(str(person), ()):
                t = ids[(ticks[ids]>=run['first']) & (ticks[ids]<run['end'])]
                t = t[points[t,:,2].sum(1)>body[t,:,2].sum(1)]
                body[t] = points[t]
                boxes[t] = np.asarray(run['boxes'])[ticks[t]-run['first']]
        # Keep contiguous animation indices, but never reuse the partner's
        # face, joints or tracked box as observations of this actor.
        gap = inferred_partner_slice(actor, n)
        body[gap] = 0
        boxes[gap] = 0
        good = body[:,:5,2]>.42
        center = (body[:,:5,:2]*good[:,:,None]).sum(1)/np.maximum(1,good.sum(1))[:,None]
        subjects.append(dict(actor=actor, index=index, ids=ids, body=body, boxes=boxes,
                             center=center, reliable=good.sum(1)>=2))
    return subjects


def _face_rows(image, detector, turns):
    import cv2
    h,w = image.shape[:2]
    b = np.ascontiguousarray(np.rot90(image, turns))
    bh,bw = b.shape[:2]
    b = cv2.copyMakeBorder(b,24,(-bh-24)%32+32,24,(-bw-24)%32+32,cv2.BORDER_CONSTANT)
    detector.setInputSize((b.shape[1],b.shape[0]))
    _, found = detector.detect(b)
    for row in ([] if found is None else found):
        x,y,size,height = row[:4]
        if size < .077*h or row[-1]<.70:
            continue
        x,y = x+.5*size-24,y+.4*height-24
        roll = np.arctan2(row[7]-row[5],row[6]-row[4])+turns*np.pi/2
        if turns == 1:
            x,y = w-y,x
        if turns == -1:
            x,y = y,h-x
        if 0 < x < w and 0 < y < h:
            # Sample towards the shoulders in the face's own frame, never a fixed screen side.
            cx,cy = round(x-np.sin(roll)*size*1.05),round(y+np.cos(roll)*size*1.05)
            r = int(size*.38)
            patch = image[max(0,cy-r):max(0,cy+r),max(0,cx-r):max(0,cx+r)]
            luma = np.median(patch) if patch.size else np.nan
            yield np.array([x,y,size,roll,row[-1],luma],float)


def _faces(path, n, width, height, tilted, cancel):
    import cv2
    if __package__:
        from .previs_dim_faces import _face_detector
    else:
        from previs_dim_faces import _face_detector
    detector = _face_detector()
    if detector is None:
        return {}
    cap = cv2.VideoCapture(str(path))
    result = {}
    try:
        for t in range(n):
            if t%12 == 0:
                cancel()
            if not cap.grab():
                break
            if t%3 and t!=n-1:
                continue
            ok,image = cap.retrieve()
            if not ok:
                continue
            short = cv2.resize(image,(640,round(640*height/width)))
            faces = list(_face_rows(short,detector,0))
            if tilted and sum(f[2]>.17*len(short) for f in faces)<2:
                for turns in (1,-1):
                    faces.extend(_face_rows(short,detector,turns))
            rows = []
            for face in sorted(faces,key=lambda x:-x[4]):
                if all(np.linalg.norm(face[:2]-f[:2])>.70*max(face[2],f[2]) for f in rows):
                    rows.append(face)
            for f in rows:
                f[:3] *= width/640
            result[t] = rows
    finally:
        cap.release()
    return result


def _curve(anchors,n,fps):
    from scipy.ndimage import median_filter, gaussian_filter1d
    times = np.array(sorted(anchors))
    xyz = np.stack([anchors[t][:4] for t in times])
    xyz[:,3] = np.unwrap(xyz[:,3])
    xyz = median_filter(xyz, size=(3,1), mode='nearest')
    trace = np.column_stack([np.interp(np.arange(n),times,col) for col in xyz.T])
    trace[:,:2] = gaussian_filter1d(trace[:,:2],.052*fps,axis=0,mode='nearest')
    trace[:,2:] = gaussian_filter1d(trace[:,2:],.115*fps,axis=0,mode='nearest')
    return trace


def _store(subject, out, kind, trace, weights, confirmed, **evidence):
    path = out/f"subject-{subject['index']}.npz"
    np.savez_compressed(path,targets=trace.astype('f'),weights=weights.astype('f'))
    subject['actor']['continuity_subject'] = dict(kind=kind, path=str(path),
        confirmed=int(confirmed), **evidence)


def _pad(subject, start, stop, cams, out, following=None):
    """Only synthesize the missing interval. Re-express every pose in the receiving camera."""
    from scipy.spatial.transform import Rotation
    a = subject['actor']
    ids = subject['ids']
    if start==ids[0] and stop==ids[-1]+1:
        return
    with np.load(a['data']) as f:
        pose = dict(f)
    right = None
    if following:
        with np.load(following['actor']['data']) as f:
            right = dict(f)
    ticks = np.arange(start,stop)
    pick = (ticks-ids[0]).clip(0,len(ids)-1)
    rotation = cams[ticks,:3,:3]
    change = rotation @ cams[ids[pick],:3,:3].transpose(0,2,1)
    result = {k: v[pick].copy() for k,v in pose.items() if len(v)==len(ids)}
    result['indices'] = ticks.astype(ids.dtype)
    missing = (ticks<ids[0]) | (ticks>ids[-1])
    for key in ('world_rotations','block_rotations'):
        if key not in pose:
            continue
        seq = result[key]
        seq[missing] = change[missing,None] @ seq[missing]
        if right is not None:
            last = right['indices'][0]
            initial = cams[ids[-1],:3,:3].T @ pose[key][-1]
            goal = cams[last,:3,:3].T @ right[key][0]
            turn = Rotation.from_matrix(goal @ initial.transpose(0,2,1)).as_rotvec()
            u = (ticks[missing]-ids[-1])/(last-ids[-1])
            angles = (u*u*(3-2*u))[:,None,None]*turn
            local = Rotation.from_rotvec(angles.reshape(-1,3)).as_matrix().reshape(len(u),-1,3,3)
            seq[missing] = rotation[missing,None] @ local @ initial
    root = result['root_positions']
    source = root[missing]-cams[ids[pick[missing]],:3,3]
    root[missing] = cams[ticks[missing],:3,3]+np.einsum('tij,tj->ti',change[missing],source)
    if right is not None:
        dest = cams[last,:3,:3].T @ (right['root_positions'][0]-cams[last,:3,3])
        origin = cams[ids[-1],:3,:3].T @ (pose['root_positions'][-1]-cams[ids[-1],:3,3])
        root[missing] += np.einsum('tij,j->ti',rotation[missing],dest-origin)*u[:,None]
    path = out/f"motion-{subject['index']}.npz"
    np.savez_compressed(path,**result)
    a['continuity_source'] = a['data']
    a['data'] = str(path)
    a['continuity_inferred'] = ticks[missing].tolist()
    subject['ids'] = ticks

def _stitch(subjects, traces, selected, shot, out, fps, shot_cams):
    """Keep the raw source-to-person assignment per interval, even after a tracker swaps IDs."""
    from scipy.ndimage import median_filter
    from scipy.spatial.transform import Rotation
    n = len(traces[0])
    cost = np.stack([[np.where(s['reliable'],np.linalg.norm(s['center']-t[:,:2],axis=1)/t[:,2],np.inf)
                      for s in subjects] for t in traces])
    # One detector row can contribute to at most one visible person per exposure.
    cost = np.where((cost<.62) & (cost<cost[::-1]),cost,np.inf)
    fragments = []
    sources = []
    for s in subjects:
        a = s['actor']
        fragments.append({key:a[key] for key in ('id','data','source_person_ids','raw','raw_sha256',
                          'raw_segments','joint_visibility','inferred_partner_range') if key in a})
        with np.load(a['data']) as bundle:
            sources.append(dict(bundle))
    shot['continuity_fragments'] = fragments
    for distances,s in zip(cost,selected):
        pick = distances.argmin(0)
        pick[~np.isfinite(distances.min(0))] = -1
        voted = median_filter(pick, size=5, mode='nearest')
        for i in range(len(subjects)):
            pick[(voted==i) & np.isfinite(distances[i])] = i
        bounds = np.r_[0,np.flatnonzero(np.diff(pick))+1,n]
        segments = [dict(first=int(lo),end=int(hi),source=int(pick[lo]))
                    for lo,hi in zip(bounds,bounds[1:]) if pick[lo]>=0]
        a = s['actor']
        a['continuity_segments'] = segments
        contributing = {str(person) for row in segments if row['end']-row['first']>=3
                        for person in fragments[row['source']]['source_person_ids']}
        a['source_person_ids'] = sorted(set(a['source_person_ids']) | contributing)
        _pad(s,0,n,shot_cams,out)
        inferred = set(a.get('continuity_inferred',()))
        protected = np.zeros(n,bool)
        for group in shot.get('contact_groups',()):
            if a['id'] in group['members']:
                for key in ('adopted_ranges','construction_ranges','transition_ranges'):
                    for lo,hi in group.get(key,()):
                        protected[lo:hi] = True
        with np.load(a['data']) as bundle:
            target = dict(bundle)
        changed = False
        ramp = max(2,round(fps*.155))
        for segment in segments:
            lo,hi,source = (segment[key] for key in ('first','end','source'))
            if hi-lo<ramp+1 or source==s['index']:
                continue
            donor = sources[source]
            ticks = np.arange(lo,hi)
            strength = np.minimum(ticks-lo+1 if lo else ramp,hi-ticks if hi<n else ramp)
            strength = np.broadcast_to(strength,(len(ticks),)).clip(0,ramp)/ramp
            strength[protected[ticks]] = 0.
            strength = strength**2*(3-2*strength)
            local = ticks-donor['indices'][0]
            for key in ('world_rotations','block_rotations'):
                if key not in donor or key not in target:
                    continue
                base = target[key][ticks]
                relative = donor[key][local] @ base.transpose(0,1,3,2)
                arc = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(len(ticks),-1,3)
                step = Rotation.from_rotvec((strength[:,None,None]*arc).reshape(-1,3)).as_matrix()
                target[key][ticks] = step.reshape(base.shape) @ base
            inferred.difference_update(ticks[strength==1].tolist())
            changed = True
        if changed:
            path = out/f"stitched-{s['index']}.npz"
            np.savez_compressed(path,**target)
            a.setdefault('continuity_source',a['data'])
            a['data'] = str(path)
            a['continuity_inferred'] = sorted(inferred)

def _pair(faces, subjects, wardrobe, n, fps, h, cams, out, shot):
    """Join split portraits only with independent, repeated two-person evidence."""
    from itertools import permutations
    if len(wardrobe.get('references',()))<3 or not 2<=len(subjects)<=4 or len(faces)<5:
        return False
    present = {str(s['actor'].get(k)) for s in subjects for k in ('id','color_id','display_color_id')}
    if not {str(wardrobe['light']),str(wardrobe['dark'])} <= present:
        return False
    big = {t:[f for f in rows if f[2]>.17*h and f[4]>=.72] for t,rows in faces.items()}
    if sum(len(r)>2 for r in big.values())>=max(3,len(big)*.15):
        return False
    both = {t:rows[:2] for t,rows in big.items() if len(rows)>=2}
    if len(both)<max(5,len(big)*.44):
        return False
    sideways = sum(abs(a[3]-b[3])>1.0 for a,b in both.values())>.50*len(both)
    first,second = {},{}
    for t,pair in both.items():
        if sideways:
            a,b = sorted(pair,key=lambda x:abs(x[3]))
            if abs(a[3])>.78 or abs(b[3])<.95:
                continue
        else:
            a,b = sorted(pair,key=lambda x:x[0])
        first[t],second[t] = a,b
    if len(first)<max(4,len(big)*.35):
        return False
    if sideways:
        sign = np.sign(np.median([b[3] for b in second.values()]))
        second = {t:f for t,f in second.items() if sign*f[3]>0}
        if len(second)<.27*len(big):
            return False
    differences = [first[t][5]-second[t][5] for t in first.keys() & second.keys()
                   if np.isfinite(first[t][5]+second[t][5])]
    if len(differences)<4 or abs(np.median(differences))<10:
        return False
    # A missed face may be filled from the other exposure only if it belongs to
    # the same roll class or remains near that side's trajectory.
    for t,rows in big.items():
        if len(rows)!=1:
            continue
        f = rows[0]
        if sideways:
            if abs(f[3])<.78:
                first[t] = f
            elif sign*f[3]>.95:
                second[t] = f
        else:
            distances = [np.linalg.norm(d[min(d,key=lambda j:abs(j-t))][:2]-f[:2]) for d in (first,second)]
            if min(distances)<1.2*f[2]:
                (first,second)[int(np.argmin(distances))][t] = f
    # Allow the second face to turn from upright to horizontal during entry.
    # Never extend a person through a real, unobserved arrival or departure.
    if sideways and min(second)>fps*.25:
        width = np.median([f[2] for f in second.values()])
        for t in range(0,min(second),2):
            if t not in first:
                continue
            alternatives = [s for s in subjects if s['reliable'][t]
                            and np.linalg.norm(s['center'][t]-first[t][:2])>width*.82]
            if len(alternatives)==1:
                p = alternatives[0]['center'][t]
                second[t] = np.array([*p,width*.82,0.,0.,np.nan])
    if any(min(row)>.50*fps or max(row)<n-1-.5*fps for row in (first,second)):
        return False
    colors = [wardrobe['light'],wardrobe['dark']]
    if np.median(differences)<0:
        colors.reverse()
    traces = [_curve(row,n,fps) for row in (first,second)]
    # Reject a third sustained body away from both independently tracked heads.
    backed = np.zeros((2,n),bool)
    scores = []
    for s in subjects:
        valid = s['reliable']
        dist = np.stack([np.linalg.norm(s['center']-trace[:,:2],axis=1)/trace[:,2] for trace in traces])
        if (valid & (dist.min(0)>1.05)).sum()>max(.6*fps,.25*n):
            return False
        backed |= valid[None,:] & (dist<.62)
        scores.append([(valid & (d<.56)).sum()+.21*len(s['ids']) for d in dist])
    if np.any(backed.sum(1)<max(3,.05*n)):
        return False
    required = {str(i) for g in shot.get('contact_groups',()) for i in g['members']}
    options = [(i,j) for i,j in permutations(range(len(subjects)),2)
               if subjects[i]['actor']['id']!=subjects[j]['actor']['id']
               and required.issubset({subjects[i]['actor']['id'],subjects[j]['actor']['id']})]
    if not options:
        return False
    def rank(pair):
        # Prefer a matching stable cast slot when rejoining several short fragments.
        return sum(scores[ix][role] + (.5*n if subjects[ix]['actor']['id']==colors[role]
                   and len(subjects)>2 and not required else 0.) for role,ix in enumerate(pair))
    i,j = max(options,key=rank)
    selected = [subjects[i],subjects[j]]
    _stitch(subjects,traces,selected,shot,out,fps,cams)
    # Keep the front/back order stable while the two bodies share a silhouette.
    # Head box width alone is unstable when a face turns in profile.
    front = 1 if sideways else int(np.argmax([np.median(t[:,2]) for t in traces]))
    separation = np.linalg.norm(traces[0][:,:2]-traces[1][:,:2],axis=1)
    for order,(subject,trace,anchors,color) in enumerate(zip(selected,traces,[first,second],colors)):
        other = traces[1-order]
        overlap = np.clip((.61*h-separation)/(.34*h),0.,1.)
        subject['actor']['display_color_id'] = str(color)
        # At extreme close range reserve space for the other head and the near arm.
        width = np.minimum(trace[:,2]*1.02,h*(.30 if sideways and order else .38))
        width = np.minimum(width,(.38-.12*overlap)*h)
        if order!=front:
            near = np.minimum(other[:,2]*1.02,h*(.30 if sideways else .38))
            near = np.minimum(near,(.38-.12*overlap)*h)
            # A small depth margin is cheaper than sliding either person across the image.
            width = np.minimum(width,near*.85)
        target = np.column_stack((trace[:,:2],width,trace[:,3],other[:,:2],overlap))
        _store(subject,out,'portrait_pair',target,np.ones(n),
               sum(f[4]>0 for f in anchors.values()),sideways=bool(sideways and order))
    shot['actors'] = [s['actor'] for s in selected]
    return True



def _continue_face(anchors, faces, free, indices, n, fps, height):
    """Attach an unclaimed, adjacent face track at a cut. Never cross the cut."""
    if len(anchors)<4:
        return {}
    result = {}
    for edge,direction in ((int(indices[0]),-1),(int(indices[-1]),1)):
        length = edge if direction<0 else n-1-edge
        if not 0<length<=.90*fps:
            continue
        t0 = min(anchors,key=lambda t:abs(t-edge))
        prev = anchors[t0]
        if abs(t0-edge)>.28*fps or prev[2]<.14*height:
            continue
        candidates = {}
        for t in sorted(faces,reverse=direction<0):
            if (t-edge)*direction<=0:
                continue
            if abs(t-t0)>.31*fps:
                break
            eligible = [f for f in free.get(t,()) if .65<f[2]/prev[2]<1.50
                        and np.linalg.norm(f[:2]-prev[:2])<.84*prev[2]]
            if len(eligible)!=1:
                continue
            prev = candidates[t] = eligible[0]
            t0 = t
        if len(candidates)>=max(2,.20*length) and (t0==0 if direction<0 else t0==n-1):
            result.update(candidates)
            for t,f in candidates.items():
                free[t] = [v for v in free[t] if v is not f]
    return result


def _edge_torso(subjects, folder, cams, shot, fps, width, height, out):
    """Recover a cropped foreground body when the merged box splits near the cut."""
    if len(subjects)<6:
        return
    manifest = _read(folder/'people.json',{})
    data = _read(folder/'people-detections.json',[])
    ticks = _source_ticks(manifest,len(cams),fps)
    assigned = {str(source):str(t['id']) for t in manifest.get('tracks',()) for source in t.get('source_ids',())}
    used = set()
    for subject in subjects:
        actor,idx = subject['actor'],subject['ids']
        gap = len(cams)-idx[-1]-1
        if (not .18*fps<=gap<=.9*fps or len(idx)<fps or actor.get('continuity_subject')
                or any(actor['id'] in g['members'] for g in shot.get('contact_groups',()))):
            continue
        last = subject['boxes'][idx[-1]]
        if (last[1]>.04*height or last[3]<.94*height or last[2]-last[0]<.63*width):
            continue
        right = last[2]>.97*width
        if not right and last[0]>.03*width:
            continue
        by_id = {}
        for t in range(idx[-1]-round(.65*fps),len(cams)):
            if ticks[t]>=len(data):
                continue
            for r in data[ticks[t]]:
                box = np.asarray(r['box'])
                key = str(r['id'])
                if key in used or assigned.get(key) in actor.get('source_person_ids',()) or r['confidence']<.34:
                    continue
                if (box[1]>.05*height or box[3]<.94*height or
                        not .23*width<box[2]-box[0]<.57*width):
                    continue
                if (box[2]<.97*width if right else box[0]>.03*width):
                    continue
                by_id.setdefault(key,{})[t] = box
        matches = [(key,rows) for key,rows in by_id.items() if
                   sum(t>idx[-1] for t in rows)>=.65*gap and sum(t<=idx[-1] for t in rows)>=2
                   and max(rows)>=len(cams)-2]
        if len(matches)!=1:
            continue
        key,rows = matches[0]
        if key in assigned:
            # The full-height edge has split out of a merged foreground box.
            # Keep one slot, and retain the late fragment as source evidence.
            candidates = [s for s in subjects if s['actor'].get('source_person_ids')==[assigned[key]]]
            if len(candidates)!=1:
                continue
            tail = candidates[0]
            late = tail['actor']
            if (tail['ids'][0]<idx[-1]-.95*fps or tail['ids'][-1]!=len(cams)-1
                    or late.get('continuity_subject') or late.get('support')
                    or any(late['id'] in g['members'] for g in shot.get('contact_groups',()))
                    or shot.get('continuity_fragments')):
                continue
            shared = np.intersect1d(idx,tail['ids'])
            if len(shared)<3:
                continue
            # Both pieces must continue to touch the same cropped edge.
            overlaps = [_overlap(subject['boxes'][t],tail['boxes'][t]) for t in shared]
            if np.mean(np.asarray(overlaps)>.83)<.8:
                continue
            shot['continuity_fragments'] = [
                {name:item[name] for name in ('id','data','source_person_ids','raw','raw_sha256',
                 'raw_segments','joint_visibility','inferred_partner_range') if name in item} for item in shot['actors']]
            actor['continuity_segments'] = [
                dict(first=int(idx[0]),end=int(idx[-1])+1,source=subject['index']),
                dict(first=int(idx[-1])+1,end=len(cams),source=tail['index'])]
            actor['source_person_ids'] = [*actor['source_person_ids'],assigned[key]]
            shot['actors'] = [item for item in shot['actors'] if item is not late]
        used.add(key)
        anchors = {t:[box[::2].mean(),-.22*height,.40*height,0.] for t,box in rows.items()}
        trace = _curve(anchors,len(cams),fps)
        start = min(rows)
        weights = np.clip((np.arange(len(cams))-start+.45*fps)/(.56*fps),0.,1.)
        _pad(subject,idx[0],len(cams),cams,out)
        _store(subject,out,'edge_torso',trace,weights,len(rows),detector=key)


def _crowd(faces, subjects, n, fps, h, out, cams=None, *, opening=False):
    """Bipartite head association prevents two merged person boxes following the same face."""
    from scipy.optimize import linear_sum_assignment
    rows = [{} for _ in subjects]
    free = {}
    for t,observed in faces.items():
        if not observed:
            continue
        costs = np.full((len(subjects),len(observed)),100.)
        for i,s in enumerate(subjects):
            if not s['reliable'][t]:
                continue
            for j,f in enumerate(observed):
                costs[i,j] = np.linalg.norm(s['center'][t]-f[:2])/f[2]
        # Every subject may decline a match. Otherwise the Hungarian solver
        # sacrifices a good match to force a background face onto an unrelated box.
        dummy = np.full((len(subjects),len(subjects)),.30 if opening else .54)
        ii,jj = linear_sum_assignment(np.hstack((costs,dummy)))
        claimed = set()
        for i,j in zip(ii,jj):
            if j<len(observed) and costs[i,j]<.54:
                rows[i][t] = observed[j]
                claimed.add(j)
        free[t] = [f for j,f in enumerate(observed) if j not in claimed]
    # Avoid overriding an isolated portrait because a few passers-by crossed it.
    if len(subjects)>2 and sum(len(r)>=3 for r in rows)<2:
        return
    for s,anchors in zip(subjects,rows):
        indices = s['ids']
        if len(anchors)<max(3,.08*len(indices)):
            continue
        if np.median([f[2] for f in anchors.values()])<.105*h:
            continue
        # Do not reframe full-height or supported characters.
        if np.mean((s['body'][indices,13:,2]>.53).sum(1)>=2)>.32 or s['actor'].get('support'):
            continue
        if opening and (indices[0]==0 or np.median([f[2] for f in anchors.values()])<.34*h):
            continue
        extra = _continue_face(anchors,faces,free,indices,n,fps,h) if cams is not None else {}
        if opening and 0 not in extra:
            continue
        if extra:
            anchors.update(extra)
            _pad(s,min(indices[0],min(extra)),max(indices[-1],max(extra))+1,cams,out)
        confirmed = len(anchors)
        measured = dict(anchors)
        for t in indices:
            if t in anchors or not s['reliable'][t]:
                continue
            nearest = min(measured,key=lambda j:abs(j-t))
            f = measured[nearest]
            if abs(nearest-t)<.38*fps and np.linalg.norm(s['center'][t]-f[:2])<.65*f[2]:
                anchors[t] = np.array([*s['center'][t],f[2],f[3]])
        trace = _curve(anchors,n,fps)
        trace[:,2] *= 1.08
        distance = np.min(np.abs(np.arange(n)[:,None]-np.array(list(anchors))),axis=1)
        weight = np.clip(2-distance/(.21*fps),0.,1.)
        _store(s,out,'crowd',trace,weight,confirmed)


def _overlap(a,b):
    area = np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return area/max(1,min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2])))


def _bridge(subjects, folder, out, fps, w, h, cams):
    """Bridge a bounded overlap, never an empty pan or a person exiting the frame."""
    if len({s['actor']['id'] for s in subjects})!=2:
        return
    detections = _read(folder/'people-detections.json', [])
    ticks = _source_ticks(_read(folder/'people.json',{}),len(cams),fps)
    for a in subjects:
        lo = int(a['ids'][-1])+1
        later = [b for b in subjects if b['actor']['id']==a['actor']['id'] and b['ids'][0]>=lo]
        if not later:
            continue
        b = min(later,key=lambda s:s['ids'][0])
        hi = int(b['ids'][0])
        if not .1*fps<=hi-lo<=1.65*fps:
            continue
        peer = next((p for p in subjects if p['ids'][0]<lo and p['ids'][-1]>=hi
                     and p['actor']['id']!=a['actor']['id']),None)
        if peer is None or a['actor'].get('support') or b['actor'].get('support'):
            continue
        ends = [(a,lo-1),(b,hi)]
        if any(_overlap(s['boxes'][t],peer['boxes'][t])<.22 or
               not .14*w < np.mean(s['boxes'][t,[0,2]]) < .86*w for s,t in ends):
            continue
        centers = {}
        for t in range(lo,hi):
            tick = ticks[t]
            if tick>=len(detections):
                break
            rows = sorted([r for r in detections[tick] if r['confidence']>=.38],
                          key=lambda r:-r['confidence'])
            if len(rows)!=2:
                continue
            box,other = [np.array(r['box']) for r in rows]
            if (_overlap(box,other)<.22 or abs(box[::2].mean()-other[::2].mean())<w*.042
                    or np.diff(other[1::2])[0]<h*.30):
                continue
            centers[t] = (other[::2].mean(),other[1]+.14*(other[3]-other[1]))
        if len(centers)<max(3,.09*(hi-lo)):
            continue
        n = len(cams)
        size = np.median([np.ptp(s['boxes'][t,::2]) for s,t in ends])*.26
        size = np.clip(size,.07*h,.15*h)
        anchors = {t:[*xy,size,0.] for t,xy in centers.items()}
        for s,t in ends:
            box = s['boxes'][t]
            p = s['center'][t] if s['reliable'][t] else [box[::2].mean(),box[1]+size*.84]
            anchors[t] = [*p,size,0.]
        trace = _curve(anchors,n,fps)
        weights = np.clip(np.minimum(np.arange(n)-lo+1,hi-np.arange(n))/(fps*.24),0.,1.)
        _pad(a,a['ids'][0],hi,cams,out,b)
        _store(a,out,'bridge',trace,weights,len(centers),gap=[lo,hi])


def _over_shoulder(subjects, wardrobe, n, fps, w, h, out):
    """With a cropped back to camera, trust paired ears and shoulders over a floor estimate."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter1d
    if len(wardrobe.get('references', ())) < 3:
        return
    lanes = []
    for identity in (wardrobe['light'], wardrobe['dark']):
        found = [s for s in subjects if str(s['actor']['id']) == str(identity)]
        if len(found) != 1:
            return
        s, = found
        ids, box, body = s['ids'], s['boxes'], s['body']
        if (s['actor'].get('support') or s['actor'].get('continuity_subject')
                or len(ids) < max(.6*fps, .65*n)):
            return
        shoulders = body[:, 5:7, 1].mean(1)
        visible = (s['reliable'] & (body[:, 3:5, 2].min(1) > .55)
                   & (body[:, 5:7, 2].min(1) > .43)
                   & (shoulders - s['center'][:, 1] > .035*h)
                   & (s['center'][:, 1] > box[:, 1]) & (shoulders < box[:, 3]))
        if visible.sum() < .6*len(ids):
            return
        feet = body[:, 15:17, 2].max(1) > .53
        near = visible & ~feet & (box[:, 3] > .94*h) & (box[:, 2]-box[:, 0] > .30*w)
        lanes.append((s, visible, feet, near.sum() > .55*len(ids)))
    if sum(near for _, _, _, near in lanes) != 1:
        return
    # Ambiguous double detections cannot drive the two rigs to the same head.
    a, b = lanes
    separate = np.linalg.norm(a[0]['center']-b[0]['center'], axis=1) > .13*h
    if (a[1] & b[1] & separate).sum() < .5*n:
        return
    for s, visible, feet, near in lanes:
        observed = visible & (separate | ~(a[1] & b[1]))
        anchors = {t:np.array([*s['center'][t], 0., 0.]) for t in np.flatnonzero(observed)}
        trace = _curve(anchors, n, fps)
        # Only fill brief measurement dropouts. No visibility or depth changes.
        weight = np.clip(1.-distance_transform_edt(~observed)/(.20*fps), 0., 1.)
        if feet.any():
            planted = gaussian_filter1d(feet.astype(float), .08*fps, mode='nearest')
            weight *= np.clip(1.-1.5*planted, 0., 1.)
        _store(s, out, 'over_shoulder', trace, weight, len(anchors), foreground=bool(near))


def prepare(data, folder, cancel, retake=None, *, output=None, report=None):
    folder = Path(folder)
    output = Path(output or folder/'presence'/'continuity')
    report = report if report is not None else _read(folder/'cast-evidence.json',{})
    wardrobe = report.get('wardrobe_pair') or {}
    fps,w,h = data['fps'],data['width'],data['height']
    for shot in data['shots']:
        cancel()
        sid = int(shot['id'])
        if retake and retake!=sid:
            continue
        actors = shot.get('actors',[])
        n = shot['end']-shot['first']
        if (n<.45*fps or len(actors)<2 or shot.get('continuity_fragments')
                or any(a.get('continuity_subject') for a in actors)):
            continue
        shot.pop('observed_back_hold', None)
        location = folder/f'shot-{sid:02d}'
        if not (location/'people.json').is_file():
            continue
        subjects = _observations(location,actors,n,fps)
        if len(subjects)<2:
            continue
        out = output/f'shot-{sid:02d}'
        out.mkdir(exist_ok=True,parents=True)
        with np.load(shot['camera']) as bundle:
            cams = bundle['camera_to_world']
        if len(cams)!=n:
            continue
        if len(subjects)==len(actors)==2 and n<=5*fps:
            if __package__:
                from . import previs_portrait_relay
            else:
                import previs_portrait_relay
            if previs_portrait_relay.recover(shot,subjects,fps,h,out):
                continue
        if len(subjects)==len(actors) and len(subjects)>=3 and not shot.get('contact_groups'):
            if __package__:
                from . import previs_interaction_pair
            else:
                import previs_interaction_pair
            if previs_interaction_pair.recover(shot, subjects, location, out, fps, w, h, cams, cancel):
                continue
            _bridge(subjects,location,out,fps,w,h,cams)
        pair = bool(wardrobe and len(subjects)==len(actors) and len(actors)<=4)
        crowd = len(actors)>=4 and len({a['id'] for a in actors})>=3 and (not shot.get('contact_groups') or len(actors)>=6)
        if crowd and len(actors)>4:
            # A fragmented two-person exchange is not a group shot.
            crowd = np.mean(np.sum([np.any(s['boxes'],axis=1) for s in subjects],axis=0)>=4)>.15
        opening = (len(actors)==len(subjects)==2 and not pair and not shot.get('contact_groups')
                   and any(0<s['ids'][0]<=.36*fps for s in subjects)
                   and any(len(other.get('actors',()))>=6 for other in data['shots']))
        if not pair and not crowd and not opening:
            continue
        faces = _faces(location/'input.mp4',n,w,h,pair,cancel)
        if pair and _pair(faces,subjects,wardrobe,n,fps,h,cams,out,shot):
            if data.get('block_model')=='REFERENCE':
                if __package__:
                    from . import previs_portrait_overlap
                else:
                    import previs_portrait_overlap
                previs_portrait_overlap.observe(shot, location, out, w, h, fps, cancel, wardrobe)
            continue
        if pair and not crowd and not shot.get('contact_groups'):
            _over_shoulder(subjects,wardrobe,n,fps,w,h,out)
        if crowd or opening:
            _crowd(faces,subjects,n,fps,h,out,cams,opening=opening)
            if crowd:
                _edge_torso(subjects,location,cams,shot,fps,w,h,out)
                if (len(subjects)==len(actors) and not shot.get('contact_groups')
                        and not shot.get('held_props') and not pair):
                    if __package__:
                        from . import previs_pair_continuity
                    else:
                        import previs_pair_continuity
                    if previs_pair_continuity.prepare(subjects,location,out,fps,w,h,cams,cancel):
                        manifest = _read(location/'people.json',{})
                        previs_pair_continuity._trim_fragments(shot,subjects,manifest,w,h,fps)
                        if data.get('block_model') == 'REFERENCE':
                            if __package__:
                                from . import previs_exchange_probe
                            else:
                                import previs_exchange_probe
                            record = previs_exchange_probe.capture(
                                shot, location/'input.mp4', (w, h), fps, cancel)
                            if record is not None:
                                shot['observed_back_hold'] = record

def fit(rig, actor, indices, matrices, roots, cameras, K, rest, fps):
    """Fit the actual head mesh in the delivered camera. Preserve relative joint angles."""
    from .previs_closeup import head_camera_points
    from .previs_deck_contact import _positions
    subject = actor['continuity_subject']
    with np.load(subject['path']) as samples:
        targets = samples['targets'][indices]
        weights = samples['weights'][indices]
    if subject.get('overlap'):
        from . import previs_portrait_overlap
        return previs_portrait_overlap.fit(rig,actor,indices,matrices,roots,cameras,K,rest,fps)
    basis = cameras[:,:3,:3]
    if subject['kind']=='portrait_pair':
        axis = _positions(matrices,roots,rest)[:,15]-roots
        body = np.einsum('tji,tj->ti',basis,axis)
        roll = np.arctan2(body[:,0],body[:,1])
        limit = np.deg2rad(73 if subject.get('sideways') else 38)
        desired = np.clip(targets[:,3],-limit,limit)
        if targets.shape[1]>4 and not subject.get('sideways'):
            away = np.tanh((targets[:,4]-targets[:,0])/targets[:,2])
            desired = desired*(1.-.62*targets[:,6]) + .28*away*targets[:,6]
        delta = np.unwrap(roll-desired)
        radius = max(1,round(.06*fps))
        delta = np.convolve(np.pad(delta,radius,mode='edge'),np.ones(2*radius+1)/(2*radius+1),'valid')
        c,s = np.cos(delta),np.sin(delta)
        turn = np.broadcast_to(np.eye(3),(len(indices),3,3)).copy()
        turn[:,0,0],turn[:,1,1] = c,c
        turn[:,1,0],turn[:,0,1] = s,-s
        # Near a cropped camera even a small depth excursion can make a
        # chest cover both faces. Limit foreshortening without changing bones.
        corrected = np.einsum('tij,tj->ti',turn,body)
        corrected /= np.maximum(np.linalg.norm(corrected,axis=1,keepdims=True),1e-6)
        goal = corrected.copy()
        goal[:,2] = np.clip(goal[:,2],-.17,.26)
        goal[:,:2] *= (np.sqrt(1-goal[:,2]**2)/np.maximum(1.e-6,np.linalg.norm(goal[:,:2],axis=1)))[:,None]
        vec = np.cross(corrected,goal)
        skew = np.zeros_like(turn)
        skew[:,0,1],skew[:,1,0] = -vec[:,2],vec[:,2]
        skew[:,1,2],skew[:,2,1] = -vec[:,0],vec[:,0]
        skew[:,2,0],skew[:,0,2] = -vec[:,1],vec[:,1]
        pitch = np.eye(3)+skew+(skew@skew)/(1+(corrected*goal).sum(1))[:,None,None]
        matrices = (basis @ pitch @ turn @ basis.transpose(0,2,1))[:,None] @ matrices
    points = head_camera_points(rig,matrices,roots,cameras)
    if points is None:
        return matrices, roots
    center = points.mean(1)
    diameter = rig.get('octap_previs_head_width',.215)
    if subject.get('overlap_pair') and targets.shape[1]>=5:
        depth = np.maximum(.70,targets[:,4])
    elif subject['kind'] in ('bridge','exchange','over_shoulder'):
        # Cropped backs and overlap fragments have unreliable apparent width.
        # Keep the measured optical depth and only follow the image bearing.
        depth = np.maximum(.70,-center[:,2])
    else:
        depth = np.maximum(.70,diameter*K[:,0,0]/np.maximum(targets[:,2],1))
    goal = np.column_stack(((targets[:,0]-K[:,0,2])*depth/K[:,0,0],
                            (K[:,1,2]-targets[:,1])*depth/K[:,1,1],-depth))
    shift = np.einsum('tij,tj->ti',basis,(goal-center)*weights[:,None])
    rig['octap_continuity_subject'] = subject['kind']
    if subject.get('overlap_pair') and targets.shape[1]==12:
        from .previs_pair_continuity import fit_arm
        matrices = fit_arm(matrices,roots+shift,rest,cameras,K,targets[:,5:])
    return matrices, roots+shift
