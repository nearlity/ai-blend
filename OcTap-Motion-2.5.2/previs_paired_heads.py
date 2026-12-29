"""Measure both heads together when one cropped actor borrows the other actor's face."""
from collections import deque
from pathlib import Path
import zipfile

import numpy as np

try:
    from .storage import read_json
except ImportError:
    from storage import read_json


def _crop_target(body, height, fps):
    n = len(body)
    if (np.count_nonzero((body[:,15:17,2]>.55).any(1))>.10*n
            or np.count_nonzero((body[:,13:15,2]>.55).any(1))>max(2,.16*n)):
        return
    ears = body[:,3:5]
    span = np.linalg.norm(ears[:,0,:2]-ears[:,1,:2],axis=1)
    middle = np.mean(ears[:,:,:2],axis=1)
    visible = ((ears[:,:,2].min(1)>.28) & (span>.155*height) & (span<.65*height)
               & (abs(ears[:,0,1]-ears[:,1,1])<.40*span)
               & (middle[:,1]>0.) & (middle[:,1]<height))
    valid = np.flatnonzero(visible)
    if len(valid)<max(5,.65*n):
        return
    if np.diff(np.r_[-1,valid,n]).max()-1>max(2,.23*fps):
        return
    # Ear separation gives a stable scale only for uncropped, nearly frontal
    # or rear views. A turning profile cannot establish subject distance.
    size = np.median(span[valid])
    if np.ptp(np.percentile(span[valid],[10,90]))>.29*size:
        return
    center = np.column_stack([np.interp(np.arange(n),valid,col[valid]) for col in middle.T])
    # Scene assembly runs in Blender with only NumPy available.
    edge = np.pad(center,((1,1),(0,0)),mode='edge')
    center = np.median([edge[:-2],edge[1:-1],edge[2:]],axis=0)
    sigma = max(.65,.037*fps)
    radius = int(3*sigma+.5)
    kernel = np.exp(-.5*(np.arange(-radius,radius+1)/sigma)**2)
    kernel /= kernel.sum()
    center = np.column_stack([np.convolve(np.pad(col,radius,mode='edge'),kernel,'valid')
                              for col in center.T])
    if np.max(np.linalg.norm(center[valid]-middle[valid],axis=1))>.32*size:
        return
    center[:,1] -= .08*size
    return np.column_stack((center,np.full(n,size*1.05)))


def _shared_drop(a, b, body_a, body_b, height, fps):
    """Two independently tracked heads descend together but the rig depth is still plausible."""
    n = len(a)
    if n > 1.2*fps or min(a[0,2], b[0,2]) < .20*height:
        return False
    signs = [np.median(np.sign(p[:,3,0]-p[:,4,0])) for p in (body_a, body_b)]
    if signs[0]*signs[1] >= 0:
        return False
    radius = max(2, round(.08*fps))
    offsets = np.stack([u[:,1]-np.median(u[:radius,1]) for u in (a,b)])
    travel = np.median(offsets[:,-radius:],axis=1)
    return bool(np.all(travel>.17*height) and
                np.percentile(abs(offsets[0]-offsets[1]),85)<.13*height and
                np.max(np.abs(np.diff(offsets)))<.15*height and
                all((body[:,5:7,2].max(1)>.4).mean()>.55 for body in (body_a,body_b)))


def _swept_wrists(fore, other, near, far, h, rate):
    """A rear-facing shoulder sweeps up from a low crop. Reject ambiguous overhead poses."""
    if (len(fore)<.60*rate or np.median(near[:,2])<1.12*np.median(far[:,2])
            or np.mean(fore[:,3,0]<fore[:,4,0])<.75
            or np.mean(other[:,3,0]>other[:,4,0])<.65):
        return
    sign = np.sign(np.median(far[:,0]-near[:,0]))
    side = int(sign>0.)
    wrist = fore[:,9+side]
    elbow = fore[:,7+side]
    leading = (wrist[:,2]>.54)&(elbow[:,2]>.46)&(wrist[:,1]<near[:,1]-.15*near[:,2])
    lifting = np.flatnonzero(leading)
    if len(lifting)<max(3,.13*rate) or np.diff(lifting).max()>.12*rate:
        return
    start = lifting[0]
    if (start<.30*rate or np.mean(fore[:start,7:9,2].max(1)<.43)<.65
            or np.mean(np.max(fore[:start,9:11,1],1)>.73*h)<.70
            or np.median(sign*(wrist[lifting,0]-near[lifting,0]))<.38*np.median(near[:,2])
            or np.mean(other[:start,9:11,2].max(1)>.5)<.45):
        return
    # An occluded partner is corroborated by the other elbow at the sweep.
    elbows = other[lifting,7:9]
    shared = (elbows[:,:,2]>.38)&(np.linalg.norm(elbows[:,:,:2]-elbow[lifting,None,:2],axis=-1)<.36*near[lifting,None,2])
    if not shared.any():
        return
    return side, wrist, elbow, lifting


def _sweep_targets(signal, target, h, fps):
    side, wrist, elbow, ids = signal
    n = len(target)
    index = np.arange(n)
    lower = wrist[:ids[0]]
    low = np.clip(np.percentile(lower[:,1],70),.70*h,.94*h)
    height = target[:,2]
    # Use the measured return to the lower crop, including the partial
    # wrist track as confidence falls on a fast release.
    radius = max(1,round(.08*fps))
    first = max(0,ids[0]-radius)
    end = min(n,ids[-1]+1+radius)
    usable = (wrist[:,2]>.39)&(elbow[:,2]>.35)
    active = np.flatnonzero(usable & (index>=first) & (index<end))
    knots = np.r_[active[0]-radius, active, active[-1]+radius]
    amplitude = np.clip((low-.26*height[active]-wrist[active,1])/(1.58*height[active]),0.,1.)
    phase = np.interp(index, knots, np.r_[0.,amplitude,0.])
    spread = np.arange(-radius,radius+1)/max(.75,.061*fps)
    window = np.exp(-.5*spread**2)
    phase = np.convolve(np.pad(phase,radius,mode='edge'),window/window.sum(),'valid')
    # Smoothing must not start a new action beyond the supported time window.
    phase[(index<first)|(index>=end)] = 0.
    offset = np.interp(index,ids,(elbow[ids,0]-target[ids,0])/height[ids])
    offset = np.convolve(np.pad(offset,radius,mode="edge"),window/window.sum(),"valid")
    return side, phase, offset


def guide_arms(rig, rotations, cameras, guide):
    from . import base_bodies
    from .previs_returning_crop import _aim
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    (side, phase, offset), near = guide
    out = rotations.copy()
    out[:,13:15] = out[:,9:10]
    for row, cam, lift, x in zip(out,cameras,phase,offset):
        for k in (0,1):
            sign = 1 if k else -1
            active = k==side
            arm = 16+k
            up = lift if active else 0.
            world = cam[:3,:3]
            if near:
                reach = np.clip(abs(x)-.55,.28,1.08) if active else .32
                upper = [sign*reach,-.90+2.1*up,-.16]
                lower = [-sign*.19,-.36+1.32*up,-.53]
            else:
                upper = [-sign*(.22+.26*up),-.73+1.2*up,.51]
                lower = [sign*(.76-.78*up),.14+.92*up,.41]
                if not active:
                    continue
            _aim(row, rest, arm, arm+2, world @ upper,1.)
            _aim(row, rest, arm+2, arm+4, world @ lower,1.)
    from .previs_portrait_overlap import _transport
    for joint in (16+side,18+side):
        _transport(out[:,joint],rest[joint+2]-rest[joint],np.ones(len(out),bool))
    return out


def close_pair(shot,data,camera,guides=None):
    """Measure short two-person close-ups with little or no leg evidence."""
    people = shot.get('actors',())
    rate = data.get('fps',0)
    count = shot.get('end',0)-shot.get('first',0)
    if (len(people)!=2 or not max(6,.25*rate)<=count<=2.5*rate
            or data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or any(data.get('cast_signature') or ()) or not shot.get('camera')
            or shot.get('paired_head_framing') or shot.get('held_props')
            or shot.get('vehicle_view') or shot.get('contact_groups')
            or len({a['id'] for a in people})!=2
            or any(len(a.get('source_person_ids',()))!=1 or a.get('schematic') or a.get('support')
                   or a.get('continuity_subject') or not a.get('data') for a in people)):
        return {}
    from . import previs_frame_continuity
    try:
        observed = previs_frame_continuity._observations(Path(shot['camera']).parent.parent,people,count,rate)
        if len(observed)!=2:
            return {}
        targets = {}
        collapsed = False
        for record in observed:
            if not np.array_equal(record['ids'],np.arange(count)):
                return {}
            actor = record['actor']
            target = _crop_target(record['body'],data['height'],rate)
            if target is None:
                return {}
            with np.load(actor['data'],allow_pickle=False) as pose:
                if 'portrait_framing' in pose:
                    return {}
                root = pose['root_positions']
            cams = camera['camera_to_world']
            if len(root)!=count or len(cams)!=count:
                return {}
            depth = -np.einsum('ij,ij->i',root-cams[:,:3,3],cams[:,:3,2])
            focal = np.asarray(camera['intrinsics'])[0,0]
            if not np.isfinite(depth).all() or depth.min()<=.2 or not np.isfinite(focal):
                return {}
            if np.median(depth*target[:,2]/focal)>.34:
                collapsed = True
            targets[actor['id']] = target
    except (OSError,KeyError,IndexError,TypeError,ValueError):
        return {}
    a,b = targets.values()
    dx = a[:,0]-b[:,0]
    drop = _shared_drop(a,b,observed[0]['body'],observed[1]['body'],data['height'],rate)
    if ((not collapsed and not drop) or np.min(dx)*np.max(dx)<=0. or
            np.min(abs(dx)/(a[:,2]+b[:,2]))<.42):
        return {}
    if guides is not None:
        for near,far in (observed,observed[::-1]):
            key=near['actor']['id']
            other=far['actor']['id']
            lift=_swept_wrists(near['body'],far['body'],targets[key],targets[other],data['height'],rate)
            if lift is not None:
                targets_arm = _sweep_targets(lift,targets[key],data['height'],rate)
                guides[key] = targets_arm, True
                guides[other] = ((1-targets_arm[0],*targets_arm[1:]),False)
    return targets


def _observations(folder, actor, manifest, rows, frames):
    ids = actor.get('source_person_ids', [])
    track = next((t for t in manifest.get('tracks', []) if [t['id']] == ids), None)
    if not track:
        return None
    points = np.full((len(frames), 17, 3), np.nan)
    boxes = np.full((len(frames), 4), np.nan)
    for run in track.get('runs', []):
        values = np.asarray(run['boxes'])
        valid = (frames >= run['first']) & (frames < run['first'] + len(values)) & (frames < run['end'])
        if valid.any():
            boxes[valid] = values[frames[valid] - run['first'], :4]
    for row in rows:
        if row.get('person_id') not in ids or not row.get('review_data_path'):
            continue
        path = Path(row['review_data_path'])/'projection-data.npz'
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as z:
                values = z['keypoints']
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            continue
        if values.shape[1:] != (17, 3):
            continue
        valid = (frames >= row['first']) & (frames < row['first'] + len(values)) & (frames < row['end'])
        points[valid] = values[frames[valid] - row['first']]
    return boxes, points


def _candidate(back, face, width, height, fps, allow_shared=False):
    box, k = back
    other, p = face
    eye = p[:, 1:3, :2].mean(1)
    span = p[:, 1, 0] - p[:, 2, 0]
    ear = p[:, 3, 0] - p[:, 4, 0]
    good = ((p[:, :3, 2].min(1) > .69) & (span > .045*width)
            & (ear > span*1.55) & (ear < span*4.3)
            & (other[:, 3] > .87*height) & (eye[:, 1] < .62*height))
    if good.sum() < max(.4*fps, .36*len(p)):
        return None
    distance = np.linalg.norm(k[:, :3, :2] - p[:, :3, :2], axis=2)
    weaker = k[:, :3, 2].mean(1) < p[:, :3, 2].mean(1) - .14
    # With source-pose detections both crops can confidently return the same
    # face. Require the nose and both eyes to coincide before checking the
    # second, independent head silhouette in the source images.
    overlap = distance < .66*span[:, None]
    borrowed = (good & overlap.any(1) & (weaker | (allow_shared & overlap.all(1)))
                & (box[:, 3] > .86*height) & ((box[:, 2]-box[:, 0]) > .30*width))
    if borrowed.sum() < max(4, .15*fps, .10*len(p)):
        return None
    side = np.sign((box[:, 0]+box[:, 2])*.5-eye[:, 0])
    edge = np.sign(np.median(side[borrowed]))
    if not edge or (side[borrowed] == edge).mean() < .9:
        return None
    width_px = np.clip(ear*1.16, span*2.45, span*3.7)
    track = np.column_stack((eye[:, 0]*.65 + (p[:, 3, 0]+p[:, 4, 0])*.175,
                             eye[:, 1]+width_px*.055, width_px))
    return edge, track, good, int(borrowed.sum())


def _matching_pair(tracks, width, height, fps):
    for allow_shared in (False, True):
        proposals = []
        for i, back in enumerate(tracks):
            if back is None:
                continue
            for j, face in enumerate(tracks):
                if i == j or face is None:
                    continue
                evidence = _candidate(back, face, width, height, fps, allow_shared)
                if evidence is not None:
                    proposals.append((i, j, evidence))
        if proposals:
            return proposals[0] if len(proposals) == 1 else None
    return None


def _smooth(samples, valid, fps):
    from scipy.ndimage import gaussian_filter1d, median_filter
    good = np.flatnonzero(valid)
    values = np.column_stack([np.interp(np.arange(len(samples)), good, axis[good]) for axis in samples.T])
    values = median_filter(values, size=(3, 1), mode='nearest')
    return gaussian_filter1d(values, max(.65, fps*.045), axis=0, mode='nearest')


def _observed_turn(points, near, partner, frontal, facing, edge, fps):
    """Resolve the direction through a front view using the actor's two profiles."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    base = (158. - 87.*facing)*(1. - frontal) + 18.*frontal
    yaw = base.copy()
    witnessed = frontal > 0
    anchors = np.flatnonzero(frontal >= .95)
    if not len(anchors):
        return yaw, witnessed
    nose = points[:, 0]
    eyes, ears = points[:, 1:3], points[:, 3:5]
    ear_x = ears[:, :, 0].mean(1)
    eye_span = np.abs(eyes[:, 0, 0] - eyes[:, 1, 0])
    signed = np.rad2deg(np.arctan2(-edge*(nose[:, 0]-ear_x), np.maximum(1., 2.*eye_span)))
    # A cropped actor may borrow the clearer face. A nose on that face
    # cannot establish either side of the foreground actor's turn.
    good = ((nose[:, 2] >= .48) & (eyes[:, :, 2].max(1) >= .55)
            & (ears[:, :, 2].max(1) >= .58)
            & (np.linalg.norm(eyes[:, :, :2]-nose[:, None, :2], axis=2).max(1) < .65*near[:, 2])
            & (np.abs(nose[:, 0]-near[:, 0]) < 1.15*near[:, 2])
            & (np.abs(nose[:, 0]-partner[:, 0]) > .30*partner[:, 2]))
    window = max(3, round(.55*fps))
    ramp = max(3, round(.32*fps))
    for group in np.split(anchors, np.flatnonzero(np.diff(anchors)>1)+1):
        lo, hi = group[[0, -1]]
        at = np.arange(max(0, lo-window), min(len(yaw), hi+window+1))
        at = at[good[at]]
        spans = np.split(at, np.flatnonzero(np.diff(at) > .22*fps)+1)
        at = next((span for span in spans if np.any((span >= lo) & (span <= hi))), at[:0])
        left = at[(at < lo) & (np.abs(signed[at]) > 50.)]
        right = at[(at > hi) & (np.abs(signed[at]) > 50.)]
        if min(len(left), len(right)) < max(2, round(.08*fps)):
            continue
        before, after = np.median(signed[left]), np.median(signed[right])
        if before*after >= 0 or min(abs(before), abs(after)) < 55.:
            continue
        if min(np.mean(signed[left]*before > 0), np.mean(signed[right]*after > 0)) < .8:
            continue
        samples = at[(at >= left[0]) & (at <= right[-1])]
        if not np.any(np.abs(signed[samples]) < 30.):
            continue
        start, end = max(0, samples[0]-ramp), min(len(yaw)-1, samples[-1]+ramp)
        if start == samples[0] or end == samples[-1]:
            continue
        # Both ends keep the back view. Choose the equivalent angle on the
        # measured side so the body continues across the front instead of reversing.
        rear = [base[start] - 360.*(before < 0), base[end] - 360.*(after < 0)]
        values = signed[samples]
        curve = np.interp(np.arange(start, end+1), np.r_[start, samples, end],
                          np.r_[rear[0], values, rear[1]])
        curve = median_filter(curve, size=3, mode='nearest')
        curve = gaussian_filter1d(curve, max(.65, .045*fps), mode='nearest')
        # Match adjacent rotations exactly at the local edit boundaries.
        curve += np.interp(np.arange(len(curve)), [0, len(curve)-1], rear-curve[[0, -1]])
        yaw[start:end+1] = curve
        witnessed[samples[0]:samples[-1]+1] = True
    return yaw, witnessed


def _contour(image, face, side):
    import cv2
    # In mirrored coordinates the occluding head is always to the right.
    h, w = image.shape
    cx, cy, span = face
    if side < 0:
        image = image[:, ::-1]
        cx = w-1-cx
    limit = min(78., np.percentile(image, 65)*.48)
    mask = (image < limit).astype('uint8')
    # At eye height, the other actor's exposed face separates their two
    # silhouettes even when both hairlines are joined along the top border.
    start = max(0, int(cx+.22*span))
    mask[:, :start] = 0
    mask[int(.72*h):] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), 'uint8'))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    options = []
    for label, ((x,y,dx,dy,area), center) in enumerate(zip(stats[1:], centers[1:]), 1):
        if not (.095*w < dx < .66*w and .15*h < dy < .73*h and y < .35*h
                and area > .018*w*h and area > .46*dx*dy and center[0] > cx+.52*span):
            continue
        # Ignore the other person's hair where it joins this component.
        l, r = [], []
        for row in range(y+int(.25*dy), y+int(.85*dy)):
            xs = np.flatnonzero(labels[row] == label)
            if not len(xs):
                continue
            runs = np.split(xs, np.flatnonzero(np.diff(xs)>1)+1)
            strand = max(runs, key=len)
            if len(strand) > .39*dx:
                l.append(strand[0])
                r.append(strand[-1])
        if len(l) < .24*dy:
            continue
        left, right = np.percentile(l, 26), np.percentile(r, 80)
        natural_width = right-left+1
        if right > w-3:
            # Estimate the hidden side only for a border-clipped contour.
            natural_width = max(natural_width, dy*.99)
        if natural_width < .93*span or natural_width > 3.2*span:
            continue
        head_x = left+natural_width*.5
        if side < 0:
            head_x = w-1-head_x
        # The lower hairline borders the white collar of a rear view. It
        # remains visible when the crown is cropped by the frame.
        head_y = y+dy-natural_width*.46
        options.append((area, [head_x, head_y, natural_width]))
    if not options:
        return None
    options.sort(reverse=True)
    if len(options)>1 and options[1][0] > .63*options[0][0]:
        return None
    return options[0][1]


def _follow_outline(images, anchor, end, extent):
    import cv2
    x, y, size = extent
    h, w = images[0].shape
    mask = np.zeros((h, w), 'uint8')
    cv2.ellipse(mask, (round(x), round(y)), (round(.43*size), round(.50*size)), 0, 0, 360, 255, -1)
    corners = cv2.goodFeaturesToTrack(images[anchor], 85, .004, 3, mask=mask)
    if corners is None:
        return {}
    step = 1 if end > anchor else -1
    result = {}
    for t in range(anchor+step, end+step, step):
        if len(corners) < 8:
            break
        pts, ok, _ = cv2.calcOpticalFlowPyrLK(images[t-step], images[t], corners, None)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(images[t], images[t-step], pts, None)
        keep = (ok[:,0]>0) & (ok2[:,0]>0) & (np.linalg.norm(back[:,0]-corners[:,0],axis=1)<1.1)
        shift = pts[keep,0]-corners[keep,0]
        if len(shift) < 8:
            break
        delta = np.median(shift, axis=0)
        coherent = np.linalg.norm(shift-delta, axis=1) < max(2., size*.025)
        if coherent.sum() < 8 or np.linalg.norm(delta) > .14*w:
            break
        x,y = np.array([x,y])+np.median(shift[coherent], axis=0)
        result[t] = np.array([x,y,size])
        corners = pts[keep][coherent]
    return result


def _bridge(images, near, scale, fps, cancel):
    valid = np.flatnonzero(np.isfinite(near[:,0]))
    for a, b in zip(valid[:-1], valid[1:]):
        if b-a < .25*fps or b-a > .95*fps:
            continue
        cancel()
        lead = _follow_outline(images, a, b, near[a]*scale)
        tail = _follow_outline(images, b, a, near[b]*scale)
        for t in range(a+1, b):
            if t not in lead or t not in tail:
                continue
            if np.linalg.norm(lead[t][:2]-tail[t][:2]) > .25*max(lead[t][2],tail[t][2]):
                continue
            mix = (t-a)/(b-a)
            near[t] = ((1-mix)*lead[t]+mix*tail[t])/scale


def _observed_face_size(actor, near, frontal, witnessed, fps):
    path = actor.get('layered_face_reference')
    if not path or not np.any(frontal >= .95):
        return
    try:
        with np.load(path, allow_pickle=False) as archive:
            if not bool(archive.get('measured_overlap', False)):
                return
            track = archive['reference']
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return
    if track.shape != near.shape:
        return
    valid = witnessed & np.isfinite(track).all(1) & (track[:, 2] > 0)
    frames = np.flatnonzero(valid)
    for group in np.split(frames, np.flatnonzero(np.diff(frames) > 1)+1):
        if not np.any(frontal[group] >= .95):
            continue
        # A separately measured face and head outline remains valid through
        # the witnessed turn to profile. Ease into the rear-hair silhouette
        # at either end, outside the independently confirmed front view.
        ramp = max(2, round(.12*fps))
        edge = np.arange(1, len(group)+1)
        weight = np.minimum(1., np.minimum(edge, edge[::-1])/ramp)
        weight = np.maximum(weight, frontal[group])
        near[group] += weight[:, None]*(track[group]-near[group])


def refine(shot, folder, data, output, cancel):
    if (data.get('people_focus') not in ('ALL', 'KEY') or len(shot['actors']) < 2
            or data.get('motion_profile') != 'SIMPLIFIED' or data.get('block_model') not in ('REFERENCE','RIGIFY')):
        return
    fps = data['fps']
    count = shot['end'] - shot['first']
    actors = [a for a in shot['actors'] if not (a.get('support') or a.get('schematic'))]
    if count < .55*fps or len(actors) < 2:
        return
    folder = Path(folder)
    manifest = read_json(folder/'people.json', {}) or {}
    source = manifest.get('prepared')
    if not source or not Path(source).is_file() or not manifest.get('fps'):
        return
    rows = read_json(folder/'people-original.json', None) or read_json(folder/'people-result.json', {}) or {}
    frames = np.rint(np.arange(count)*manifest['fps']/fps).astype(int)
    tracks = [_observations(folder, actor, manifest, rows.get('results', []), frames) for actor in actors]
    w, h = data['width'], data['height']
    result = _matching_pair(tracks, w, h, fps)
    if result is None:
        return
    i, j, (edge, target, anchors, votes) = result
    cast_ids = [actor['id'] for actor in shot['actors']]
    if any(cast_ids.count(actors[index]['id']) != 1 for index in (i, j)):
        return
    observed = _smooth(target, anchors, fps)
    import cv2
    cap = cv2.VideoCapture(str(source))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(rate) or rate <= 0:
            return
        step = np.rint(np.arange(count)*rate/fps).astype(int)
        sw = min(w, 320)
        sh = max(1, round(h*sw/w))
        scale = np.array([sw/w, sh/h, sw/w])
        near = np.full((count, 3), np.nan)
        center_visible = np.zeros(count, dtype=bool)
        images = deque(maxlen=max(2, int(.95*fps)+1))
        previous = None
        cursor = -1
        for t, wanted in enumerate(step):
            cancel()
            while cursor < wanted:
                ok, frame = cap.read()
                if not ok:
                    return
                cursor += 1
            gray = cv2.cvtColor(cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            images.append(gray)
            bounds = _contour(gray, observed[t]*scale, edge)
            if bounds is not None:
                near[t] = bounds/scale
                center_visible[t] = 0 <= bounds[0] < sw and 0 <= bounds[1] < sh
                if previous is not None and .25*fps <= t-previous < len(images):
                    _bridge(list(images)[-(t-previous+1):], near[previous:t+1], scale, fps, cancel)
                previous = t
    finally:
        cap.release()
    # A cropped sleeve or torso can form a dark edge through the whole shot.
    # A head inferred wholly beyond the frame never provides a camera anchor.
    if not np.any(center_visible[1:] & center_visible[:-1]):
        return
    valid = np.isfinite(near[:, 0])
    good = np.flatnonzero(valid)
    if (len(good) < .7*count or good[0] > .38*fps or good[-1] < count-1-.38*fps
            or np.max(np.diff(good), initial=0) > .65*fps):
        return
    near = _smooth(near, valid, fps)
    # Both silhouettes share a camera. Preserve the measured foreground order
    # even if only part of the larger head is visible at the image boundary.
    near[:, 2] = np.maximum(near[:, 2], observed[:, 2]*1.18)
    k = tracks[i][1]
    facing = ((k[:, :3, 2].min(1) > .63)
              & (abs(k[:, 0, 0]-near[:, 0]) < .4*near[:, 2])
              & (abs(k[:, 0, 0]-observed[:, 0]) > .48*observed[:, 2]))
    from scipy.ndimage import gaussian_filter1d
    weight = gaussian_filter1d(facing.astype(float), max(1., fps*.11), mode='nearest')
    try:
        from . import previs_paired_face
    except ImportError:
        import previs_paired_face
    face, weight, frontal, partner_front = previs_paired_face.refine(
        source, near, observed, anchors, weight, scale, fps, cancel)
    near = previs_paired_face.refit_occlusion(source, near, observed, face, edge, scale, fps, cancel)
    observed = face
    # When the near actor's shoulders reach the lower crop and the detector
    # has no wrist or elbow on that side, a raised hand is unsupported.
    shoulder = k[:, 5:7, 1]
    missing = ((np.nan_to_num(k[:, 7:9, 2]) < .52) & (np.nan_to_num(k[:, 9:11, 2]) < .52))
    cropped = gaussian_filter1d((missing & (shoulder > h*.68)).astype(float),
                                max(1., fps*.12), axis=0, mode='nearest')
    # Similar head sizes provide too little depth separation to place an
    # unseen arm safely between both people. Keep its measured pose there.
    separation = np.clip((near[:, 2]/observed[:, 2]-1.25)/.25, 0., 1.)
    cropped *= (separation**2*(3.-2.*separation))[:, None]
    dest = Path(output)/f"shot-{int(shot['id']):02d}"/'paired-heads.npz'
    dest.parent.mkdir(parents=True, exist_ok=True)
    turn, witnessed = _observed_turn(k, near, observed, frontal, weight, edge, fps)
    _observed_face_size(actors[i], near, frontal, witnessed, fps)
    np.savez_compressed(dest, near=near, partner=observed, facing=weight, frontal=frontal, partner_front=partner_front, cropped_arms=cropped, turn_yaw=turn)
    shot['paired_head_framing'] = dict(path=str(dest), near=actors[i]['id'], partner=actors[j]['id'],
                                       edge=int(edge), borrowed_samples=votes, contour_samples=len(good))
    # Recover a cropped edge only for the measured foreground actor. The
    # existing tracker verifies the outline in both flow directions.
    if actors[i].get('data'):
        try:
            from . import previs_crop_continuity
        except ImportError:
            import previs_crop_continuity
        source_tracks = {t['id']: dict(t, fps=manifest['fps']) for t in manifest.get('tracks', [])}
        source_track = source_tracks[actors[i]['source_person_ids'][0]]
        if source_track.get('edge_observations'):
            previs_crop_continuity.extend(actors[i], shot, folder, data, source_tracks, output,
                                         cancel, partner=actors[j])

    if len(actors) > 2:
        try:
            from . import previs_identity
        except ImportError:
            import previs_identity
        previs_identity.reconcile_face_fragment(shot, actors, tracks, manifest, frames, step,
                                               near, observed, partner_front, cancel)



def _limit_hidden_arms(rotations, rest, cameras, evidence):
    from . import previs_deck_contact
    up = cameras[:, :3, 1]
    for side in range(2):
        for joint, child, limit in ((16+side, 18+side, -.55), (18+side, 20+side, -.05)):
            bone = rest[child]-rest[joint]
            direction = rotations[:, joint] @ (bone/np.linalg.norm(bone))
            elevation = (direction*up).sum(1)
            for t in np.flatnonzero((elevation > limit) & (evidence[:, side] > .001)):
                lateral = direction[t]-elevation[t]*up[t]
                if np.linalg.norm(lateral) < .02:
                    lateral = cameras[t, :3, 0] * (1 if side else -1)
                lateral /= np.linalg.norm(lateral)
                target = lateral*np.sqrt(1-limit**2) + limit*up[t]
                angle = np.arccos(np.clip(direction[t]@target, -1., 1.))
                delta = previs_deck_contact._rotate(direction[t], target, angle*evidence[t, side])
                chain = [j for j in (16+side, 18+side, 20+side, 22+side) if j >= joint]
                rotations[t,chain] = delta @ rotations[t,chain]


def members(pair, actors):
    if not pair:
        return set()
    if 'partner' in pair:
        return {pair['near'], pair['partner']}
    # Old two-person manifests recorded only the foreground member.
    return {actor['id'] for actor in actors}


def fit(rig, actor, indices, rotations, cameras, intrinsics, pair, evidence):
    from . import base_bodies, previs_portrait_framing
    near = actor['id'] == pair['near']
    if near:
        # A face confidently reacquired on this actor permits turning toward
        # the partner; a borrowed nose cannot turn the back of a head around.
        yaw = 158. - 87.*evidence['facing'][indices]
        if 'frontal' in evidence:
            front = evidence['frontal'][indices]
            yaw = (1.-front)*yaw + front*18.
        if 'turn_yaw' in evidence:
            yaw = evidence['turn_yaw'][indices]
        angle = np.deg2rad(yaw)
        up = cameras[:, :3, 1]
        forward = (np.cos(angle)[:,None]*cameras[:, :3, 2]
                   - pair['edge']*np.sin(angle)[:,None]*cameras[:, :3, 0])
        basis = np.stack((np.cross(up, forward), up, forward), axis=-1)
        rotations = (basis @ rotations[:, 9].transpose(0, 2, 1))[:, None] @ rotations
        rotations[:, [12, 15]] = basis[:, None]
    elif 'partner_front' in evidence:
        # Independent facial features can remain visible on the far actor while
        # its original 3D head points away. Rotate only when those features
        # have been followed across consecutive images.
        from mathutils import Matrix
        confidence = evidence['partner_front'][indices]
        if np.any(confidence):
            rotations = rotations.copy()
            inward = Matrix.Rotation(pair['edge']*.20, 3, 'Y')
            for t in np.flatnonzero(confidence > 0):
                goal = (Matrix(cameras[t,:3,:3].tolist()) @ inward).to_quaternion()
                for joint, share in ((12, .55), (15, 1.)):
                    old = Matrix(rotations[t,joint].tolist()).to_quaternion()
                    rotations[t,joint] = np.array(old.slerp(goal, float(confidence[t]*share)).to_matrix())
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    if near and 'cropped_arms' in evidence:
        _limit_hidden_arms(rotations, rest, cameras, evidence['cropped_arms'][indices])
    center = np.array(rig['octap_previs_head_center']) @ base_bodies.MODEL_TO_BODY
    observed = evidence['near' if near else 'partner'][indices]
    roots = previs_portrait_framing.frame_roots(rotations, rest, center,
                                                rig['octap_previs_head_width'], observed, cameras, intrinsics)
    return rotations, roots
