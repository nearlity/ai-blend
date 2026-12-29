"""Bridge an isolated same-owner fall only with a measured sideways torso in the gap."""
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import previs_contact_gap as contact, previs_geometry as geo, previs_support
else:
    import previs_contact_gap as contact, previs_geometry as geo, previs_support


def _fragment(actors, routes, fps):
    if len(actors) != len(routes) or len({str(a['id']) for a in actors}) != 2:
        return
    pairs = []
    for i, (src, first, end, owner) in enumerate(routes):
        if not .14*fps <= end-first <= .45*fps or src != owner:
            continue
        if not any(source == src and stop == first and assigned != owner
                   for source, _, stop, assigned in routes):
            continue
        for j, (other, start, stop, who) in enumerate(routes):
            if (other != who or other == src or start-first < fps or not .30*fps <= start-end <= fps
                    or stop-start < .5*fps or actors[i]['id'] != actors[j]['id']
                    or actors[i]['kind'] != actors[j]['kind']
                    or actors[i].get('height_scale', 1.) != actors[j].get('height_scale', 1.)
                    or any(k not in (i,j) and lo < start and hi > end
                           for k, (_, lo, hi, _) in enumerate(routes))):
                continue
            pairs.append((i, j))
    if len(pairs) == 1:
        return pairs[0]


def _witness(rows, start, stop, size, sign, fps):
    # Body-part scores and travel direction must agree over several independent
    # frames. The detector often proposes a reversed skeleton in a fast turn.
    w, h = size
    good = []
    for tick, row in rows:
        torso = row[[5,6,11,12]]
        if (not np.isfinite(row).all() or np.count_nonzero(row[:,2] > .35) < 8
                or torso[:,2].min() < .25 or torso[:,2].mean() < .35):
            continue
        upper, lower = torso[:2,:2].mean(0), torso[2:,:2].mean(0)
        if (sign*(upper[0]-lower[0]) < .05*w or not .12*h < np.linalg.norm(lower-upper) < .64*h
                or np.any(torso[:,:2] < 0.) or np.any(torso[:,:2] > np.array(size))):
            continue
        good.append((tick,row))
    if len(good) < max(3, round(fps*.1)):
        return
    times = [t for t, _ in good]
    mid = round(float(np.median(times)))
    if (not start+.22*(stop-start) < mid < stop-.20*(stop-start)
            or max(np.diff(times)) > .16*fps):
        return
    samples = np.stack([p for _,p in good])
    center = samples[:,11:13,:2].mean(1)
    if np.max(np.linalg.norm(np.diff(center,axis=0),axis=1)/np.diff(times)) > .16*w:
        return
    return mid, np.median(samples,axis=0), times


def _observe(folder, first, end, size, sign, fps, repeats, cancel):
    import cv2
    from rtmlib import RTMPose
    if __package__:
        from .runtime import runtime_root
    else:
        from runtime import runtime_root
    checkpoint = runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'
    if not checkpoint.is_file():
        return
    try:
        # Use the installed Unicode-aware loader for non-ASCII resource directories.
        backend = 'opencv' if str(checkpoint).isascii() else 'onnxruntime'
        model = RTMPose(str(checkpoint), backend=backend, device='cpu')
    except cv2.error:
        return
    lut = np.uint8((np.arange(256)/255.)**.45*255.)
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    poses = []
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, first) or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-first) > .25:
            return
        for tick in range(first,end):
            cancel()
            ok, image = cap.read()
            if not ok or image.shape[:2] != size[::-1]:
                return
            if tick in repeats:
                continue
            gray = cv2.cvtColor(np.rot90(image, sign), cv2.COLOR_BGR2GRAY)
            lifted = cv2.cvtColor(cv2.LUT(gray,lut), cv2.COLOR_GRAY2BGR)
            xy, prob = model(lifted)
            points = xy[0,:,::-1].copy()
            axis = int(sign < 0)
            points[:,axis] = size[axis]-1-points[:,axis]
            poses.append((tick,np.column_stack((points,prob[0]))))
    except cv2.error:
        return
    finally:
        cap.release()
    return _witness(poses,first,end,size,sign,fps)


def _project(points, view, lens):
    camera = (points-view[:,:3,3][:,None])@view[:,:3,:3]
    if (camera[...,2] > -.25).any():
        raise ValueError('Depth too small')
    scale = np.stack((lens[:,0,0],-lens[:,1,1]),axis=1)
    return camera[...,:2]/-camera[...,2:] * scale[:,None] + lens[:,None,:2,2]


def _rays(uv, z, view, lens):
    direction = np.column_stack(((uv[:,0]-lens[:,0,2])/lens[:,0,0],
                                 (lens[:,1,2]-uv[:,1])/lens[:,1,1],-np.ones(len(z))))
    rays = np.einsum('tij,tj->ti',view[:,:3,:3],direction)
    if rays[:,2].max() > -.10:
        raise ValueError('No floor support')
    origin = view[:,:3,3]
    return origin + rays*((z-origin[:,2])/rays[:,2])[:,None]


def _choose(landing, rest, origin, anchor, view, lens, width):
    # Search only rigid turns of the actual landing. Joint angles, bone lengths
    # and the direction of gravity remain constrained by that person's pose.
    from scipy.spatial.transform import Rotation
    axis = previs_support.joint_positions(landing[None],np.zeros((1,3)),rest)[0,15]
    axis = axis/np.linalg.norm(axis)
    roll = Rotation.from_rotvec(np.deg2rad(np.arange(-145,146,5))[:,None]*axis).as_matrix()
    yaw = Rotation.from_euler('z',np.deg2rad(np.arange(-60,61,5))[:,None]).as_matrix()
    turns = (yaw[:,None]@roll[None]).reshape(-1,3,3)
    poses = turns[:,None]@landing
    xyz = previs_support.joint_positions(poses,np.broadcast_to(origin,(len(turns),3)),rest)
    uv = _project(xyz[:,[15,16,17,18,19,20,21,1,2,4,5,7,8]],view[None],lens[None])
    selected = anchor[[0,5,6,7,8,9,10,11,12,13,14,15,16]]
    keep = selected[:,2] > .30
    delta = (uv-uv[:,7:9].mean(1,keepdims=True))-(selected[:,:2]-selected[7:9,:2].mean(0))
    err = np.sqrt(np.mean(np.sum(delta[:,keep]**2,axis=2),axis=1))
    best = int(np.argmin(err))
    if err[best] < .15*width and err[best] < .8*err[len(err)//2]:
        return turns[best], float(err[best])


def _ease(x):
    y = np.clip(x,0.,1.)
    return y*y*(3.-2.*y)


def _path(first, last, u):
    return np.concatenate((first[None],contact._pose(first,last,u[1:-1],np.zeros((len(u),3))),last[None]))


def _poses(before, after, turn, total, pivot):
    # Start releasing the legs when the source pelvis begins descending.
    # Keep the measured torso unchanged until the last detected exposure.
    from scipy.spatial.transform import Rotation
    n = len(before)
    mid = turn@after
    left = _path(before[-1],mid,_ease(np.linspace(0.,1.,pivot-n+2)))
    right = _path(mid,after,_ease(np.linspace(0.,1.,total-pivot)))
    result = np.concatenate((before[:-1],left[:-1],right))
    legs = [1,2,4,5,7,8,10,11]
    t = np.arange(pivot+1)/max(1,n+.25*(pivot-n))
    phase = _path(before[0],mid,_ease(t))[:-1]
    aligned = result[:pivot,0]@phase[:,0].swapaxes(1,2)
    # Share the transition between world and pelvic frames. Leaving either
    # entirely fixed can cross the thighs or cause a large root correction.
    aligned = Rotation.from_rotvec(.5*Rotation.from_matrix(aligned).as_rotvec()).as_matrix()
    result[:pivot,legs] = aligned[:,None]@phase[:,legs]
    return result.astype(before.dtype)


def _sweep(rows, size, sign):
    """Two exposures must agree on an extended leg before the silhouette breaks."""
    found = []
    for index, row in rows:
        if row.shape != (17,3) or not np.isfinite(row).all():
            continue
        for side in (0,1):
            p = row[[11+side,13+side,15+side]]
            if (p[0,2] < .30 or min(p[1:,2]) < .45 or p[:,2].mean() < .48
                    or np.any(p[:,:2] < 0) or np.any(p[:,:2] >= size)):
                continue
            u, v = np.diff(p[:,:2], axis=0)
            lengths = np.linalg.norm([u,v],axis=1)
            if (min(sign*u[0],sign*v[0]) < .15*size[0]
                    or abs(u[1]+v[1]) > .5*abs(u[0]+v[0])
                    or min(lengths) < .55*max(lengths)
                    or u@v < .87*np.prod(lengths)):
                continue
            found.append((index,side,row))
    if len(found) < 2 or len({s for _,s,_ in found}) > 1:
        return
    k,side,row = found[-1]
    center = row[11:13,:2].mean(0)
    shoulder = row[5:7,:2].mean(0)
    if (k < 3 or k-found[0][0] < 2 or min(row[[0,5,6,11,12],2]) < .40
            or row[[11+side,13+side,15+side],2].min() < .58
            or sign*(row[0,0]-center[0]) < .12*size[0]
            or sign*(shoulder[0]-center[0]) < .07*size[0]
            or abs(center[1]-row[0,1]) > .25*size[1]):
        return
    return k,side,row


def _launch(layer, manifest, first, stop, repeats, size, sign):
    ids = layer.get('source_person_ids',())
    tracks = [t for t in manifest.get('tracks',()) if str(t['id']) in ids]
    if len(tracks) != 1 or not tracks[0].get('pose_observations'):
        return
    with np.load(tracks[0]['pose_observations'],allow_pickle=False) as data:
        points = data['keypoints'][first:stop].copy()
        seen = data['measured_joints'][first:stop]
        decoded = data['decoded_source_frames'][first:stop]
    if (points.shape != (stop-first,17,3) or seen.shape != points.shape[:2]
            or decoded.shape != (stop-first,)):
        return
    points[:,:,2] *= seen
    rows = [(i,p) for i,p in enumerate(points) if first+i not in repeats
            and decoded[i] >= 0 and (not i or decoded[i] > decoded[i-1])]
    return _sweep(rows,size,sign)


def _fold(layer, launch, poses, root, pivot, repeats, view, lens, ground, rest, resources, fps):
    """A near-screen leg and a low shoulder can invert a full-body fit."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    if __package__:
        from .previs_block_motion import align
    else:
        from previs_block_motion import align

    k,side,row = launch
    phase = np.cumsum(~np.asarray(repeats[k:pivot+1],bool))-1
    if not len(phase) or phase[0] or phase[-1] < max(4,round(.18*fps)):
        return
    center = row[11:13,:2].mean(0)

    def axis(delta,depth):
        vector = delta*[1,-1]
        return view[k,:3,:2]@(vector/np.linalg.norm(vector))+depth*view[k,:3,2]

    def sweep(bones,turn,weight):
        angle = Rotation.from_matrix(turn).as_rotvec()
        r = Rotation.from_rotvec(weight[:,None]*angle).as_matrix()
        return r[:,None] @ poses[:k+1,bones]

    # Keep the launch's yaw, aim the trunk at the observed head and
    # allow the arms to follow the fold. The far leg carries the weight.
    tick = np.arange(k+1)
    u = (tick+1)/(k+1)
    u[0] = 0.
    fold = _ease(1.55*u)
    spine = previs_support.joint_positions(poses[k:k+1],np.zeros((1,3)),rest)[0,15]
    turn = align(spine,axis(row[0,:2]-center,-.25))
    trial = poses.copy()
    trial[:k+1] = sweep(slice(None),turn,fold)
    trial[:k+1,16:24] = sweep(slice(16,24),turn,1.5*fold)
    other = [b+1-side for b in (1,4,7,10)]
    trial[:k+1,other] = sweep(other,turn,.3*fold)
    leg = row[[11+side,13+side,15+side],:2]
    for bones,delta in zip(([1+side],[4+side,7+side,10+side]),np.diff(leg,axis=0)):
        b = bones[0]
        direction = poses[k,b]@(rest[b+3]-rest[b])
        trial[:k+1,bones] = sweep(bones,align(direction,axis(delta,.8)),_ease(2.35*u))
    trial[k:pivot+1] = _path(trial[k],poses[pivot],1.-(1.-phase/phase[-1])**2)

    # Follow only partway toward the observed pelvis. Keep the measured
    # landing and both endpoints intact. Check the camera fit before use.
    skin = contact._mesh(layer,trial[:pivot+1],root[:pivot+1],resources)
    floor_z = root[:pivot+1,2]-(skin[:,:,2].min(1)-ground)
    wish = _rays(center[None],floor_z[k:k+1],view[k:k+1],lens[k:k+1])[0]
    t = np.arange(pivot+1)
    follow = _ease(np.where(t <= k,t/k,(pivot-t)/(pivot-k)))
    xyz = root.copy()
    xyz[:pivot+1] += .5*(wish-root[k])*follow[:,None]
    xyz[:pivot+1,2] = root[:pivot+1,2]+(floor_z-root[:pivot+1,2])*_ease(t/(k+1))
    xyz[1:pivot] = gaussian_filter1d(xyz[:pivot+1],max(.65,.043*fps),axis=0,mode='nearest')[1:-1]
    xyz[[0,pivot]] = root[[0,pivot]]
    speed = np.linalg.norm(np.diff(xyz,axis=0),axis=1)*fps
    if not np.isfinite(speed).all() or speed.max() > 6.:
        return

    def error(r,x):
        points = previs_support.joint_positions(r[k:k+1],x[k:k+1],rest)
        uv = _project(points[:,[15,1+side,4+side,7+side]],view[k:k+1],lens[k:k+1])[0]
        target = np.vstack((row[0,:2],leg))
        return np.linalg.norm(uv-target,axis=1).mean()
    if error(trial,xyz) < .8*error(poses,root):
        return trial,xyz


def _depth(actors, layer, first, stop, launch, manifest, repeats, rest, cam, lens, fps, out):
    """Restore depth on the exiting partner only when both scale cues agree."""
    exiting = []
    for a in actors:
        if a['id'] == layer['id']:
            continue
        with np.load(a['data'],allow_pickle=False) as source:
            ticks = source['indices']
            if ticks[0] == first and ticks[-1] < stop:
                exiting.append((a,ticks))
    if len(exiting) != 1:
        return
    partner,ticks = exiting[0]
    if len(ticks) < 4 or not np.all(np.diff(ticks) == 1):
        return
    previous = []
    for a in actors:
        if a['id'] != partner['id'] or a is partner:
            continue
        with np.load(a['data'],allow_pickle=False) as source:
            ix = source['indices']
            if ix[-1] == first-1:
                previous.append((a,len(ix)))
            elif first <= ix[0] < stop+.4*fps:
                return
    if len(previous) != 1 or previous[0][1] < .65*fps:
        return
    earlier = previous[0][0]
    if earlier['source_person_ids'] != layer['source_person_ids']:
        return
    tracks = [t for t in manifest['tracks'] if str(t['id']) in partner['source_person_ids']]
    if len(tracks) != 1 or not tracks[0].get('pose_observations'):
        return
    with np.load(tracks[0]['pose_observations'],allow_pickle=False) as src:
        p = src['keypoints'][ticks].copy()
        p[:,:,2] *= src['measured_joints'][ticks]
    if np.any((p[:,15:17,2] > .40) & (p[:,15:17,1] < .95*manifest['height'])):
        return
    good = (p[:,[5,6,11,12],2].min(1) >= .30) & np.array([t not in repeats for t in ticks])
    if good.sum() < 3 or not np.isfinite(p[good]).all():
        return
    hips = p[good,11:13,:2].mean(1)
    shoulders = p[good,5:7,:2].mean(1)
    height = np.median(hips[:,1]-shoulders[:,1])
    movement = hips[-1,0]-hips[0,0]
    k,side,row = launch
    span = row[15+side,:2]-row[11+side,:2]
    if height < .22*manifest['height'] or abs(movement) < .10*manifest['width'] or movement*span[0] <= 0:
        return
    # A large near-horizontal leg and a short, upright torso independently
    # constrain relative depth. Only the person without reliable foot support can move.
    length = np.linalg.norm(rest[7+side]-rest[1+side])
    focal = lens[k,0,0]
    behind = focal*np.linalg.norm(rest[16]-rest[1])/height
    front = focal*length/np.linalg.norm(span)
    if not .50 < behind-front < 2.5:
        return
    right = np.median(cam[:len(ticks),:2,0],axis=0)
    forward = -np.median(cam[:len(ticks),:2,2],axis=0)
    axis = forward+np.clip(movement/focal,-.3,.3)*right
    offset = axis/np.linalg.norm(axis)*min(.90*length,behind-front)
    fade = round(.60*fps)
    pending = []
    for i,a in enumerate((earlier,partner)):
        with np.load(a['data'],allow_pickle=False) as src:
            segment = dict(src)
        xyz = segment['root_positions']
        start = 0 if i else len(xyz)-fade
        w = np.ones(len(xyz)) if i else _ease(np.arange(1,fade+1)/fade)
        xyz[start:,:2] += w[:,None]*offset
        if not np.isfinite(xyz).all() or np.max(np.linalg.norm(np.diff(xyz[start:],axis=0),axis=1))*fps > 5.:
            return
        dest = out/f'fall-depth-{i}.npz'
        np.savez_compressed(dest,**segment)
        pending.append((a,dest))
    for a,dest in pending:
        a.update(depth_source=a['data'],data=str(dest))
    return float(np.linalg.norm(offset))


def recover(shot, actors, routes, folder, manifest, out, fps, cancel):
    if (not 15 <= fps <= 60 or not np.isfinite(shot.get('ground_z',np.nan))
            or shot.get('held_props') or shot.get('contact_groups') or manifest.get('cut_frames')):
        return
    pair = _fragment(actors,routes,fps)
    if pair is None:
        return
    i,j = pair
    _,first,start,_ = routes[i]
    _,end,_,_ = routes[j]
    if any(actors[k].get(key) for k in (i,j) for key in (
            'presence','support','role_type','seat_event','continuity_subject','inferred_partner_range')):
        return
    hits = json.loads((folder/'people-detections.json').read_bytes())
    if (len(hits) != shot['end']-shot['first'] or any(hits[start:end])
            or not any(hits[start-3:start]) or not hits[end]):
        return
    def load(k):
        with np.load(actors[k]['data'],allow_pickle=False) as data:
            return dict(data)
    a,b = load(i),load(j)
    if (set(a)-{'root_positions','world_rotations','indices','block_rotations'} or set(a) != set(b)
            or not np.array_equal(a['indices'],np.arange(first,start)) or b['indices'][0] != end):
        return
    layer = actors[i]
    ground = shot['ground_z']
    height = a['root_positions'][:,2]-ground
    if (height[0]-height[-1] < .16 or not -.04 < height[-1] < .42
            or not .08 < b['root_positions'][0,2]-ground < .53):
        return
    with np.load(shot['camera'],allow_pickle=False) as cam:
        view,lens = [cam[k][first:end+1] for k in ('camera_to_world','intrinsics_frames')]
    resources = contact._resources(Path(contact.__file__).parent)
    rest = resources[0]['joints'][int(layer['kind']=='BASE_2')]@geo.MODEL_TO_BODY
    rest = rest*layer.get('height_scale',1.)
    land = b['world_rotations'][0]
    xyz = previs_support.joint_positions(land[None],b['root_positions'][:1],rest)
    uv = _project(xyz,view[-1:],lens[-1:])[0]
    dx = uv[15,0]-uv[0,0]
    size = manifest['width'],manifest['height']
    if abs(dx) < .09*size[0] or abs(xyz[0,15,2]-xyz[0,0,2]) > .28:
        return
    witness = _observe(folder,start,end,size,int(np.sign(dx)),fps,
                       set(shot.get('repeated_exposures',())),cancel)
    if witness is None:
        return
    tick,anchor,measured = witness
    pivot = tick-first
    n = end-first+1
    trajectory = np.concatenate((a['root_positions'][:-1],np.linspace(
        a['root_positions'][-1],b['root_positions'][0],end-start+2)))
    uv = _project(trajectory[:,None],view,lens)[:,0]
    shift = anchor[11:13,:2].mean(0)-uv[pivot]
    if np.linalg.norm(shift) > .22*size[0]:
        return
    t = np.linspace(0.,1.,n)
    uv += np.sin(np.pi*t[:,None])**2*shift
    expected = _rays(uv,trajectory[:,2],view,lens)[pivot]
    choice = _choose(land,rest,expected,anchor,view[pivot],lens[pivot],size[0])
    if choice is None:
        return
    turn,error = choice
    motion = dict(indices=np.arange(first,end,dtype=a['indices'].dtype))
    for k in ('world_rotations','block_rotations'):
        if k in a:
            motion[k] = _poses(a[k],b[k][0],turn,n,pivot)[:-1]
    poses = np.concatenate((motion['world_rotations'],land[None]))
    skin = contact._mesh(layer,poses,trajectory,resources)
    residual = skin[:,:,2].min(1)-ground
    landing = _rays(uv,trajectory[:,2]-residual,view,lens)
    follow = _ease(np.minimum(t/.45,(1.-t)/.35))
    goal = trajectory+(landing-trajectory)*(.71*follow[:,None])
    goal[:,2] = trajectory[:,2]-residual*_ease(np.arange(n)/max(1,start-first-1))
    goal[-1] = trajectory[-1]
    from zipfile import BadZipFile
    rear = None
    try:
        repeats = set(shot.get('repeated_exposures',()))
        launch = _launch(layer,manifest,first,start,repeats,size,int(np.sign(dx)))
        if launch is not None:
            folded = _fold(layer,launch,poses,goal,pivot,[t in repeats for t in range(first,end+1)],
                           view,lens,ground,rest,resources,fps)
            if folded is not None:
                # An isolated fold can block the partner's only exit. Keep
                # both tracks unchanged until their joint fit is complete.
                staged = [dict(actor) for actor in actors]
                rear = _depth(staged,layer,first,start,launch,manifest,repeats,rest,view,lens,fps,out)
    except (OSError,ValueError,IndexError,TypeError,KeyError,EOFError,BadZipFile,np.linalg.LinAlgError):
        pass
    if rear is not None:
        trial,goal = folded
        if 'block_rotations' in motion:
            delta = trial[:pivot] @ poses[:pivot].swapaxes(-1,-2)
            motion['block_rotations'][:pivot] = delta @ motion['block_rotations'][:pivot]
        motion['world_rotations'] = trial[:-1]
    speed = np.max(np.linalg.norm(np.diff(goal,axis=0),axis=1))*fps
    if speed > 6. or not np.isfinite(goal).all():
        return
    motion['root_positions'] = goal[:-1].astype(a['root_positions'].dtype)
    if not all(np.isfinite(v).all() for v in motion.values()):
        return
    dest = out/f'fall-{i}.npz'
    np.savez_compressed(dest,**motion)
    if rear is not None:
        for actor, candidate in zip(actors, staged):
            actor.update(candidate)
    layer.update(continuity_source=layer['data'],data=str(dest),inferred_fall_range=[start,end],
                 continuity_inferred=sorted(set(layer.get('continuity_inferred',())).union(range(first+1,end))))
    return dict(first=start,end=end,actor=layer['id'],pose_frames=measured,rear_adjustment=rear,
                fit_px=error,peak_speed=float(speed),launch_first=first,
                measured_leg_sweep=rear is not None)
