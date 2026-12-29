"""Resolve a merged foreground pair in a crowd from two-sided joint and image evidence."""

from collections import defaultdict

import numpy as np


def _prominent(s, w, h):
    a = s['actor']
    if (a.get('support') or a.get('continuity_subject') or a.get('hand_supports')
            or a.get('assignment_source') or a.get('role_type') or a.get('schematic')):
        return False
    ids = s['ids']
    box = s['boxes'][ids]
    body = s['body'][ids]
    return (np.median(box[:,3]-box[:,1]) > .59*h and np.median(box[:,2]-box[:,0]) > .12*w
            and np.mean(box[:,3] > .94*h) > .55 and np.mean(body[:,15:,2] > .55) < .15)


def _touch(s, peer, ids, h, fps):
    """Independently located shoulders and a sustained wrist on the other torso."""
    p, q = s['body'][ids], peer['body'][ids]
    a, b = p[:,5:7], q[:,5:7]
    valid = (np.minimum(a[:,:,2], b[:,:,2]).min(1) > .5)
    ca, cb = a[:,:,:2].mean(1), b[:,:,:2].mean(1)
    distinct = np.linalg.norm(ca-cb, axis=1) > .09*h
    wrists = q[:,9:11]
    distance = np.linalg.norm(wrists[:,:,None,:2]-a[:,None,:,:2], axis=-1)
    close = ((wrists[:,:,None,2] > .6) & (distance < .135*h)).any((1,2))
    good = valid & distinct & close
    if good.sum() < max(5,.42*fps):
        return False
    # Two static neighbours can appear to touch. Require their separation to
    # change as well as common motion along the screen.
    shift = ca[good,0]-cb[good,0]
    return (np.ptp(shift) > .07*h and np.ptp(ca[good,0]) > .08*h and np.ptp(cb[good,0]) > .08*h)


def _candidates(subjects, fps, w, h):
    """Same assigned identity on either side, with only one possible partner."""
    grouped = defaultdict(list)
    for s in subjects:
        grouped[str(s['actor']['id'])].append(s)
    if len(grouped) < 3:
        return
    for who, pair in grouped.items():
        if len(pair) != 2:
            continue
        a,b = sorted(pair, key=lambda x:x['ids'][0])
        lo,hi = int(a['ids'][-1])+1,int(b['ids'][0])
        if (not .12*fps <= hi-lo <= 2*fps or min(len(a['ids']),len(b['ids'])) < fps
                or a['actor'].get('kind') != b['actor'].get('kind')
                or a['actor'].get('color_id') != b['actor'].get('color_id')
                or not all(_prominent(s,w,h) for s in (a,b))):
            continue
        partners = []
        for other, parts in grouped.items():
            if other == who or len(parts) != 1:
                continue
            peer = parts[0]
            if (peer['ids'][0] > lo-.6*fps or peer['ids'][-1] < hi+.6*fps
                    or not _prominent(peer,w,h)):
                continue
            box = peer['boxes'][lo:hi]
            if np.mean((box[:,3]-box[:,1]) > .55*h) < .90:
                continue
            for s,t in ((a,lo-1),(b,hi)):
                x,y = s['boxes'][t],peer['boxes'][t]
                shared = (np.minimum(x[2:],y[2:])-np.maximum(x[:2],y[:2])).clip(0)
                if (not .14*w < x[::2].mean() < .86*w or np.prod(shared) < .30*np.prod(x[2:]-x[:2])
                        or not _touch(s,peer,s['ids'],h,fps)):
                    break
            else:
                partners.append(peer)
        if len(partners) == 1:
            yield a,b,partners[0],lo,hi


def _patch(a, b, r):
    """Uniform support over the source limb, including both cap regions."""
    step = max(1,int(round(r/5)))
    x,y = np.mgrid[int(min(a[0],b[0])-r):int(max(a[0],b[0])+r):step,
                   int(min(a[1],b[1])-r):int(max(a[1],b[1])+r):step]
    xy = np.c_[x.ravel(),y.ravel()]
    p = np.clip((xy-a)@(b-a)/max(1.,np.dot(b-a,b-a)),0.,1.)
    return xy[np.linalg.norm(xy-(a+p[:,None]*(b-a)),axis=1)<r].astype('f')


def _motion(grays, start, end, a, b, radius, cancel):
    """Forward/backward patch flow. Never reacquire a dropped feature on a bystander."""
    import cv2
    photo = grays[start]
    h,w = photo.shape
    points = _patch(a,b,radius)
    points = points[((points>=0)&(points<np.array([w-1,h-1]))).all(1)]
    if len(points) < 20:
        return {}
    seed = points.copy()
    reference = photo[tuple(seed.astype(int).T[::-1])].astype(float)
    if reference.std() < 9.:
        return {}
    step = 1 if end>start else -1
    size = max(9,round(1.25*radius))|1
    evidence = {}
    required = max(12,len(points)*.10)
    for t in range(start+step,end+step,step):
        cancel()
        before,after = grays[t-step],grays[t]
        new,ok,error = cv2.calcOpticalFlowPyrLK(before,after,points,None,winSize=(size,size),maxLevel=2)
        back,seen,_ = cv2.calcOpticalFlowPyrLK(after,before,new,None,winSize=(size,size),maxLevel=2)
        live = ((ok.ravel()>0) & (seen.ravel()>0) & (error.ravel()<15)
                & (np.linalg.norm(back-points,axis=1)<1.)
                & ((new>=0)&(new<[w-1,h-1])).all(1))
        if live.sum() < required:
            break
        seed,points,reference = seed[live],new[live],reference[live]
        values = after[tuple(np.rint(points).astype(int).T[::-1])].astype(float)
        if (min(reference.std(),values.std()) < 8. or np.corrcoef(reference,values)[0,1] < .40
                or np.median(np.abs(values-reference)) > 34):
            break
        evidence[t] = np.median(points-seed,axis=0)
    return evidence


def _heads(s, h, fps, *, omit=None):
    from scipy.ndimage import gaussian_filter1d,median_filter
    p = s['body'][:,5:7]
    shoulder = p[:,:,:2].mean(1)
    valid = (p[:,:,2].min(1)>.45) & (np.linalg.norm(p[:,0,:2]-p[:,1,:2],axis=1)>.02*h)
    above = shoulder[:,1]-s['boxes'][:,1]
    valid &= (above>.09*h)&(above<.36*h)
    ids = np.flatnonzero(valid)
    if len(ids)<max(5,.3*fps):
        return None
    xy = shoulder.copy()
    xy[:,1] -= .48*np.median(above[ids])
    if omit is not None:
        # A separated shoulder pair can still have a bad crop. Require
        # usable head anchors nearby on both sides before interpolating.
        radius = max(2,round(.16*fps))
        usable = valid & ~omit
        edges = np.flatnonzero(np.diff(np.r_[False,omit,False]))
        for x,y in edges.reshape(-1,2):
            if not (usable[max(0,x-radius):x].any() and usable[y:y+radius].any()):
                return None
        ids = ids[~omit[ids]]
        if len(ids)<max(5,.3*fps):
            return None
    xy = np.column_stack([np.interp(np.arange(len(p)),ids,axis[ids]) for axis in xy.T])
    return gaussian_filter1d(median_filter(xy,(3,1),mode='nearest'),.06*fps,axis=0,mode='nearest')


def _bridge(gray, left, right, lo, hi, h, cancel):
    """Accept only a two-sided image path, never a lone box or proximity."""
    radius = max(5,round(.045*h))
    paths = []
    for start,end,xy in ((lo-1,hi,left[lo-1]),(hi,lo-1,right[hi])):
        trace = _motion(gray,start,end,xy-[.03*h,0],xy+[.03*h,0],radius,cancel)
        paths.append({t:xy+delta for t,delta in trace.items() if lo<=t<hi})
    before,after = paths
    common = sorted(before.keys()&after.keys())
    if len(common) < .23*(hi-lo) or len(before.keys()|after.keys()) < hi-lo:
        return None
    if np.median([np.linalg.norm(before[t]-after[t]) for t in common]) > .17*h:
        return None
    result = []
    for t in range(lo,hi):
        u = np.clip((t-common[0]+1)/(len(common)+1),0.,1.)
        result.append((1.-u)*before.get(t,after.get(t))+u*after.get(t,before.get(t)))
    return np.asarray(result)


def _tail(gray, peer, lead, first, n, fps, h, w, cancel):
    """Follow an existing arm across the front person's shoulder, ending at evidence loss."""
    if not 0 < n-first <= 2.5*fps or lead['ids'][-1]!=n-1:
        return {}
    start = first-1
    p,q = peer['body'],lead['body']
    times = np.arange(max(int(lead['ids'][0]),first-round(.55*fps)),first)
    if len(times)<.35*fps:
        return {}
    shoulder = q[times,5:7]
    for elbow,wrist in ((7,9),(8,10)):
        hand = p[times,wrist]
        touches = ((np.linalg.norm(hand[:,None,:2]-shoulder[:,:,:2],axis=2)<.085*h)
                   & (shoulder[:,:,2]>.60)).any(1)
        touches &= (np.minimum(hand[:,2],p[times,elbow,2])>.62)
        a,b = p[start,[elbow,wrist],:2]
        if (not touches[-1] or touches.mean()<.70 or not .05*h<np.linalg.norm(a-b)<.30*h
                or not .12*w<min(a[0],b[0])<=max(a[0],b[0])<.88*w):
            continue
        flow = _motion(gray,start,n-1,a,b,max(5,round(.039*h)),cancel)
        kept = {}
        for t,shift in flow.items():
            sh = q[t,5:7]
            close = np.linalg.norm(sh[:,:2]-(b+shift),axis=1) < .12*h
            if not (close & (sh[:,2]>.6)).any():
                break
            kept[t] = shift
        if len(kept) >= min(.2*fps,n-first):
            return kept
    return {}


def _read_patches(path, first, last, w, h, cancel):
    """Bound the total memory and read the unaltered shot clock."""
    import cv2
    if (last-first)*w*h > 128*1024*1024:
        return {}
    cap = cv2.VideoCapture(str(path))
    frames = {}
    try:
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
            return {}
        for t in range(first,last):
            cancel()
            ok,img = cap.read()
            if not ok or img.shape[:2] != (h,w):
                return {}
            frames[t] = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    return frames


def _depth(s, cams):
    with np.load(s['actor']['data'],allow_pickle=False) as pose:
        ids = pose['indices']
        roots = pose['root_positions']
    values = np.einsum('ij,ij->i',cams[ids,:3,3]-roots,cams[ids,:3,2])
    return np.interp(np.arange(len(cams)),ids,values)


def _returns_to_lane(p, q, x, y, h, fps):
    """Confirm both people on the same respective sides of a short dropout."""
    radius = max(2,round(.16*fps))
    offsets = []
    for span in (slice(max(0,x-radius),x),slice(y,y+radius)):
        valid = np.minimum(p[span,:,2],q[span,:,2]).min(1)>.5
        shift = (p[span,:,:2]-q[span,:,:2]).mean(1)
        observed = shift[valid & (np.linalg.norm(shift,axis=1)>.09*h)]
        if len(observed)<2:
            return False
        offsets.append(np.median(observed,axis=0))
    return np.linalg.norm(offsets[0]-offsets[1])<.06*h


def _same_shoulders(peer, lead, hi, end, h, fps, *, cams=None):
    """Reject a short copy of the other person's skeleton bounded by two snaps."""
    p,q = peer['body'][:,5:7],lead['body'][:,5:7]
    shared = (np.linalg.norm(p[:,:,:2]-q[:,:,:2],axis=-1).max(1)<.035*h)
    shared &= np.minimum(p[:,:,2],q[:,:,2]).min(1)>.5
    jumps = np.flatnonzero(np.linalg.norm(np.diff(p[:,:,:2].mean(1),axis=0),axis=1)>.10*h)+1
    reject = np.zeros(len(p),bool)
    heading = None
    for x,y in zip(jumps,jumps[1:]):
        if not hi<x<y<end or y-x>.40*fps:
            continue
        count = shared[x:y].sum()
        if count>=max(2,.35*(y-x)):
            reject[x:y] = True
            continue
        # A tracker may emit just one duplicate before losing the other
        # skeleton. Only disregard the head samples if the camera-relative
        # body direction snaps away AND back at the same two boundaries.
        if (cams is None or count!=1 or y-x<3
                or not np.all(shared[x:y] | (q[x:y,:,2].max(1)<.2))
                or not _returns_to_lane(p,q,x,y,h,fps)):
            continue
        if heading is None:
            heading = np.full(len(p),np.nan)
            with np.load(peer['actor']['data'],allow_pickle=False) as pose:
                ids = pose['indices']
                heading[ids] = _facing(pose['world_rotations'],cams[ids,:3,:3])
        if (np.cos(heading[x]-heading[x-1])<-.2 and np.cos(heading[y]-heading[y-1])<-.2
                and np.cos(heading[x-1]-heading[y])>.45):
            reject[x:y] = True
    return reject


def _facing(rot, basis):
    side = (basis.transpose(0,2,1) @ rot[:,0])[:,:,0]
    return np.unwrap(np.arctan2(side[:,2],side[:,0]))


def _reconcile_rotations(peer, b, cams, clash, lo, hi, fps, out, tail):
    """A merged crop can briefly yield the *other* actor's complete pose."""
    from scipy.spatial.transform import Rotation
    from scipy.ndimage import gaussian_filter1d
    actor = peer['actor']
    with np.load(actor['data'],allow_pickle=False) as f:
        pose = dict(f)
    with np.load(b['actor']['data'],allow_pickle=False) as f:
        leader = _facing(f['world_rotations'],cams[f['indices'],:3,:3])
    ids = pose['indices']
    basis = cams[ids,:3,:3]
    heading = _facing(pose['world_rotations'],basis)
    jumps = np.flatnonzero(np.abs(np.diff(heading))>np.deg2rad(28.))+1
    spans = []
    lead_missing = b['body'][:,5:7,2].max(1)<.2
    for x,y in zip(jumps,jumps[1:]):
        if y-x<3 or y-x>.85*fps:
            continue
        first,last = ids[x],ids[y]
        merged = lo<=first<last<=hi
        if not merged and not (hi<=first and lead_missing[first:last].mean()>.50):
            continue
        left,right = max(0,x-round(.12*fps)),min(len(ids)-1,y+round(.12*fps))
        middle = np.median(heading[x:y])
        if (np.cos(heading[left]-heading[right])<.45 or np.cos(heading[left]-middle)>-.2
                or np.cos(heading[right]-middle)>-.2):
            continue
        spans.append((left,right))
        for key in ('world_rotations','block_rotations'):
            if key not in pose:
                continue
            value = pose[key]
            start = basis[left].T @ value[left]
            goal = basis[right].T @ value[right]
            turn = Rotation.from_matrix(goal @ start.transpose(0,2,1)).as_rotvec()
            u = np.arange(1,right-left,dtype=float)/(right-left)
            angles = (u*u*(3.-2.*u))[:,None,None]*turn
            local = Rotation.from_rotvec(angles.reshape(-1,3)).as_matrix().reshape(len(u),-1,3,3)
            value[left+1:right] = basis[left+1:right,None] @ local @ start
    turns = []
    if tail and clash.any():
        # A shared pair of shoulders plus a simultaneous near-180° snap
        # indicates the merged crop changed owner. Continue only while the
        # original arm remains visibly attached to the same turning partner.
        for x in jumps:
            tick = ids[x]
            start = x-round(.6*fps)
            if (start<1 or ids[start]<hi or not clash[tick] or min(tail)-tick>1.5*fps
                    or np.cos(heading[x]-heading[x-1])>-.5):
                continue
            other = leader[ids[start:]-hi]
            difference = heading[start:x]-other[:x-start]
            if np.mean(np.cos(difference)<-.6)<.8 or np.cos(heading[x]-other[x-start])<.65:
                continue
            desired = other[x-start:]+np.median(difference)
            correction = desired-heading[x:]
            # Blend toward the last independently witnessed orientation.
            correction += (heading[x-1]-desired[0])*np.exp(-np.arange(len(desired))/(.18*fps))
            corrected = gaussian_filter1d(np.r_[heading[:x],heading[x:]+correction],.06*fps)
            angles = np.zeros((len(correction),3))
            angles[:,1] = heading[x:]-corrected[x:]
            turn = basis[x:] @ Rotation.from_rotvec(angles).as_matrix() @ basis[x:].transpose(0,2,1)
            for key in ('world_rotations','block_rotations'):
                if key in pose:
                    pose[key][x:] = turn[:,None] @ pose[key][x:]
            turns = [int(tick),int(ids[-1]+1)]
            break
    if not spans and not turns:
        return
    path = out/f"ownership-{peer['index']}.npz"
    np.savez_compressed(path,**pose)
    actor.setdefault('continuity_source',actor['data'])
    actor['data'] = str(path)
    actor['continuity_orientation'] = dict(interpolated=[[int(ids[u])+1,int(ids[v])] for u,v in spans],
                                           shared_shoulders=turns)



def _edge_fragment(s, w, h, fps):
    """A persistent frame-edge fragment without a single independent shoulder pair."""
    a = s['actor']
    if (len(s['ids'])<fps or a.get('support') or a.get('continuity_subject') or a.get('hand_supports')
            or a.get('assignment_source') or a.get('region_confirmed') or a.get('schematic')
            or a.get('role_type') or len(a.get('source_person_ids',()))!=1):
        return False
    body,boxes = s['body'][s['ids']],s['boxes'][s['ids']]
    if not (np.all(boxes[:,2]>.98*w) or np.all(boxes[:,0]<.02*w)):
        return False
    if (np.any(boxes[:,2]-boxes[:,0]>.17*w) or np.median(boxes[:,3]-boxes[:,1])>.40*h
            or np.any(boxes[:,2]<=boxes[:,0]) or np.any(boxes[:,3]<=boxes[:,1])):
        return False
    seen = (body[:,:,2]>.4).any(1)
    head = (body[:,:5,2]>.55).sum(1)>=2
    shoulder = body[:,5:7]
    supported = shoulder[:,:,2].min(1)>.4
    extent = np.linalg.norm(shoulder[:,0,:2]-shoulder[:,1,:2],axis=1)
    return seen.mean()>.6 and head.mean()<.10 and not np.any(supported & (extent>.008*h))


def _trim_fragments(shot, subjects, manifest, w, h, fps):
    """Retain the raw track and ALL decision. Do not invent an entire body for a sliver."""
    if len(subjects)<5 or shot.get('stage_roles') or shot.get('continuity_fragments'):
        return
    tracks = {str(t['id']):t for t in manifest.get('tracks',())}
    removed = []
    for s in subjects:
        if not _edge_fragment(s,w,h,fps):
            continue
        a = s['actor']
        key = str(a['source_person_ids'][0])
        track = tracks.get(key)
        if not track or track.get('region_confirmed') or track.get('role_type'):
            continue
        if sum(x['actor']['id']==a['id'] for x in subjects)!=1:
            continue
        removed.append(dict(actor=a['id'], track=key, reason='edge_without_distinct_shoulders'))
        shot['actors'].remove(a)
    if removed:
        shot['unresolved_edge_fragments'] = removed


def _contact_trace(peer, lead, end, tail, depths, h, fps):
    """Preserve the observed limb side and its changing screen-space bearing."""
    if not tail:
        return None
    from scipy.ndimage import gaussian_filter1d
    s = peer['body']
    q = lead['body']
    t = end-1
    start = t
    for i in range(t,max(0,t-round(1.5*fps)),-1):
        if q[i,5:7,2].max()<.6:
            break
        start = i
    for side in (0,1):
        elbow,hand = 7+side,9+side
        if min(s[t,elbow,2],s[t,hand,2])<.62:
            continue
        if np.min(np.linalg.norm(s[t,hand,:2]-q[t,5:7,:2],axis=1))>.085*h:
            continue
        u = t
        for i in range(t-1,start-1,-1):
            near = np.linalg.norm(s[i,hand,:2]-q[i,5:7,:2],axis=1)<.1*h
            if min(s[i,elbow,2],s[i,hand,2])<.6 or not near.any():
                break
            u = i
        if end-u<max(3,.2*fps):
            continue
        result = np.zeros((len(s),7))
        last = max(tail)+1
        ids = np.arange(u,last)
        base = s[u:end][:,[elbow,hand],:2]
        crop = np.stack([base[-1]+tail[i] for i in range(end,last)])
        values = np.concatenate([base,crop]).reshape(len(ids),4)
        result[ids,:4] = gaussian_filter1d(values,.05*fps,axis=0,mode='nearest')
        result[ids,4] = side
        result[ids,5] = np.clip((ids-u)/(.24*fps),0.,1.)
        result[ids,6] = depths[ids]
        return result


def fit_arm(matrices, roots, rest, cameras, K, targets):
    """Use the existing two-link solver only on a tracked shoulder contact."""
    from .previs_block_motion import align
    from .previs_limb_ground import solve_chain
    from .previs_deck_contact import _positions
    joints = _positions(matrices,roots,rest)
    result = matrices.copy()
    for i in np.flatnonzero(targets[:,5]>0):
        ex,ey,wx,wy,side,weight,depth = targets[i]
        a,b,c = 16+int(side),18+int(side),20+int(side)
        start,middle,end = joints[i,[a,b,c]]
        camera,eye = cameras[i,:3,:3],cameras[i,:3,3]
        z = (eye-start)@camera[:,2]
        if not .1 < z-depth < .9:
            continue
        def lift(x,y,d):
            return eye+camera @ np.array([(x-K[i,0,2])*d/K[i,0,0],(K[i,1,2]-y)*d/K[i,1,1],-d])
        # Lay the wrist across the near surface, keeping the elbow outside
        # the partner's outline. The solver clamps reach to the real bones.
        goal = lift(wx,wy,max(z-.42,depth-.12))
        bend = lift(ex,ey,.5*(z+depth))
        outward = start-joints[i,17-int(side)]
        bend += .30*outward/max(np.linalg.norm(outward),1.e-6)
        solved = solve_chain(start,middle,end,end+(goal-end)*weight,middle+(bend-middle)*weight,-np.inf)
        if solved is None:
            continue
        elbow,wrist = solved
        upper = align(middle-start,elbow-start)
        lower = align(end-middle,wrist-elbow)
        result[i,a] = upper @ matrices[i,a]
        result[i,[b,c,c+2]] = lower @ matrices[i,[b,c,c+2]]
    return result


def prepare(subjects, folder, out, fps, w, h, cams, cancel):
    """Add evidence only for the uniquely supported pair. Keep all other identities intact."""
    from scipy.ndimage import gaussian_filter1d
    if __package__:
        from .previs_frame_continuity import _pad, _store
    else:
        from previs_frame_continuity import _pad, _store
    pairs = list(_candidates(subjects,fps,w,h))
    if len(pairs)!=1:
        return False
    a,b,peer,lo,hi = pairs[0]
    n = len(cams)
    end = int(peer['ids'][-1])+1
    inside = _read_patches(folder/'input.mp4',lo-1,hi+1,w,h,cancel)
    if not inside:
        return False
    clash = _same_shoulders(peer,b,hi,end,h,fps)
    resolved = dict(peer,body=peer['body'].copy())
    resolved['body'][clash] = 0
    left,right,front = (_heads(s,h,fps) for s in (a,b,resolved))
    if any(x is None for x in (left,right,front)):
        return False
    # A single duplicate plus a pose reversal can invalidate a local head
    # position. It cannot retime the depth exchange or change a tail turn.
    isolated = _same_shoulders(peer,b,hi,end,h,fps,cams=cams) & ~clash
    adjustment = None
    if isolated.any():
        clean = _heads(resolved,h,fps,omit=isolated)
        if clean is not None:
            adjustment = clean-front
            # Restore lateral separation only. Shoulder ownership gives no
            # new evidence for a change in height above the cropped floor.
            adjustment[:,1] = 0.
            adjustment[:hi] = 0.
            adjustment[end:] = 0.
        else:
            isolated[:] = False
    bridge = _bridge(inside,left,right,lo,hi,h,cancel)
    other = _bridge(inside,front,front,lo,hi,h,cancel)
    if bridge is None or other is None or np.max(np.linalg.norm(bridge-other,axis=1))>.32*h:
        return False
    left[lo:hi] = bridge
    front[lo:hi] = other
    # A merging box itself never licenses a tail. Only extend while the same
    # arm can still be tracked on the other actor's moving shoulder.
    tail = {}
    if 0<n-end<=2.5*fps and b['ids'][-1]==n-1:
        frames = _read_patches(folder/'input.mp4',end-1,n,w,h,cancel)
        if frames:
            tail = _tail(frames,peer,b,end,n,fps,h,w,cancel)
    if tail:
        anchor = end-1
        offset = front[anchor]-right[anchor]
        for t,shift in tail.items():
            # As the remaining texture approaches the partner, keep the
            # inferred head behind the occluder, without cloning its pose.
            relative = front[anchor]+shift-right[t]
            distance = min(np.linalg.norm(offset),np.linalg.norm(relative))
            front[t] = right[t]+relative*min(1.,distance/max(1.,np.linalg.norm(relative)))
    lead = np.where((np.arange(n)<hi)[:,None],left,right)
    first = max(int(a['ids'][0]),int(peer['ids'][0]))
    valid = np.arange(n)
    # Ground settlement can perturb cropped bodies. Retain measured source
    # depth except for the witnessed order at the two occlusions.
    z = np.where(valid<hi,_depth(a,cams),_depth(b,cams))
    z[lo:hi] = np.interp(valid[lo:hi],[lo-1,hi],[z[lo-1],z[hi]])
    other_z = _depth(peer,cams)
    if not np.isfinite(np.c_[z,other_z]).all() or min(z.min(),other_z.min())<.8:
        return False
    mid = .5*(z+other_z)
    near_gap = np.clip(1.-np.maximum.reduce((lo-valid-1,valid-hi,np.zeros(n)))/(.55*fps),0.,1.)
    rear = np.clip(1.-np.maximum(0,end-valid-1)/(.60*fps),0.,1.) if tail else np.zeros(n)
    rear *= 1.-near_gap
    if tail:
        # Switch depth order where independently located shoulders have
        # opened up most, not at a missed detection or a segment boundary.
        low = hi+round(.30*fps)
        high = end-round(.30*fps)
        if high>low:
            separation = np.abs(lead[:,0]-front[:,0])
            turn = low+np.argmax(gaussian_filter1d(separation,.2*fps)[low:high])
            order = np.tanh((turn-valid)/max(1.,.26*fps))
            half = .31*order
            z = mid+half
            other_z = mid-half
    z = z*(1.-near_gap-rear)+near_gap*(mid+.33)+rear*(mid-.15)
    other_z = other_z*(1.-near_gap-rear)+near_gap*(mid-.33)+rear*(mid+.15)
    arm = _contact_trace(peer,b,end,tail,z,h,fps)
    _pad(a,int(a['ids'][0]),hi,cams,out,b)
    if tail:
        _pad(peer,int(peer['ids'][0]),max(tail)+1,cams,out)
    _reconcile_rotations(peer,b,cams,clash,lo,hi,fps,out,tail)
    window = np.clip(1.-np.maximum.reduce((first-valid,valid-(end+len(tail)-1),np.zeros(n)))/(.24*fps),0.,1.)
    for s,xy,depth in ((a,lead,z),(b,lead,z),(peer,front,other_z)):
        if s is peer and adjustment is not None:
            xy = xy+adjustment
        target = np.c_[gaussian_filter1d(xy,.05*fps,axis=0,mode='nearest'),np.ones(n),np.zeros(n),
                       gaussian_filter1d(depth,.12*fps,mode='nearest')]
        if s is peer and arm is not None:
            target = np.c_[target,arm]
        _store(s,out,'exchange',target,window,hi-lo,overlap_pair=True,
               gap=[lo,hi],observed_arm=[end,end+len(tail)] if tail else [],
               rejected_shared_shoulders=np.flatnonzero(clash | isolated).tolist())
    return True
