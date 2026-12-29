"""Test an ambiguous left/right pose change against the visible moving surface."""
from pathlib import Path
import numpy as np


_OPPOSITE = {7: 8, 8: 7, 9: 10, 10: 9, 13: 14, 14: 13, 15: 16, 16: 15}
_PARENT = {7: 5, 8: 6, 9: 7, 10: 8, 13: 11, 14: 12, 15: 13, 16: 14}


def possible_crossings(pose, height):
    """Find isolated excursions to the opposite limb on both adjacent exposures."""
    flags = np.zeros(pose.shape[:2], bool)
    if len(pose) < 3:
        return flags
    for joint, opposite in _OPPOSITE.items():
        mid = pose[1:-1, joint]
        suspect = np.isfinite(mid).all(1) & (mid[:, 2] >= .5)
        for nb in (pose[:-2], pose[2:]):
            own, other = nb[:, joint], nb[:, opposite]
            distance = np.linalg.norm(mid[:, :2]-own[:, :2], axis=1)
            closer = np.linalg.norm(mid[:, :2]-other[:, :2], axis=1)
            suspect &= ((own[:, 2] >= .65) & (other[:, 2] >= .55)
                        & (distance > max(3., .026*height)) & (closer < .65*distance))
        flags[1:-1, joint] = suspect
    return flags


def surface_delta(previous, current, xy):
    """Require multiple textured, returning tracks around the anatomical endpoint."""
    import cv2

    h, w = previous.shape
    x, y = np.rint(xy).astype(int)
    radius = int(np.clip(round(h*.018), 4, 12))
    if not (radius+1 <= x < w-radius-1 and radius+1 <= y < h-radius-1):
        return None
    left, top = x-radius, y-radius
    patch = previous[top:y+radius+1, left:x+radius+1]
    points = cv2.goodFeaturesToTrack(patch, 30, .035, 2., blockSize=3)
    if points is None or len(points) < 4 or patch.std() < 5:
        return None
    points = np.ascontiguousarray(points+np.array([left, top], np.float32))
    options = dict(winSize=(13, 13), maxLevel=2)
    forward, visible, err = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    if forward is None:
        return None
    back, returned, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **options)
    if back is None:
        return None
    near = np.linalg.norm(points[:, 0]-xy, axis=1)
    good = (visible.ravel().astype(bool) & returned.ravel().astype(bool)
            & (np.linalg.norm(back[:, 0]-points[:, 0], axis=1) < .75)
            & (err.ravel() < 14.) & (near <= radius))
    if good.sum() < max(4, .5*(near <= radius).sum()) or not np.any(near[good] < .65*radius):
        return None
    motion = (forward-points)[good, 0]
    delta = np.median(motion, axis=0)
    spread = np.linalg.norm(motion-delta, axis=1)
    if np.percentile(spread, 75) > max(.9, .004*h):
        return None
    return delta


def _matches_own_surface(before, after, start, candidate, competitor):
    import cv2

    def descriptor(image, point):
        raw = cv2.getRectSubPix(image, (7, 7), tuple(map(float, point))).astype(float)
        if raw.std() < 4:
            return None
        centered = raw-raw.mean()
        return centered/np.linalg.norm(centered)

    old = descriptor(before, start)
    new = descriptor(after, candidate)
    other = descriptor(after, competitor)
    if old is None or new is None:
        return False
    agreement = np.sum(old*new)
    return agreement >= .62 and (other is None or agreement >= np.sum(old*other)+.15)


def resolve_triplet(images, primary, secondary, scale):
    """Recover a jump only when both adjacent surfaces arrive at the same location."""
    recovered = np.zeros_like(primary[1])
    height = images[1].shape[0]
    use = possible_crossings(primary, height/scale[1])[1]
    for joint in np.flatnonzero(use):
        opposite = _OPPOSITE[joint]
        anchors = []
        for side in (0, 2):
            obs = primary[side, joint]
            other = primary[side, opposite]
            vit = secondary[side, joint]
            if (vit[2] < .65 or np.linalg.norm((vit[:2]-obs[:2])*scale) > max(2., .014*height)):
                break
            xy = obs[:2]*scale
            if np.linalg.norm(xy-other[:2]*scale) < max(6., .036*height):
                break
            delta = surface_delta(images[side], images[1], xy)
            rival_delta = surface_delta(images[side], images[1], other[:2]*scale)
            if delta is None or rival_delta is None:
                break
            point = xy+delta
            wrong = primary[1, joint, :2]*scale
            distance = np.linalg.norm(wrong-point)
            if (distance < max(4., .025*height)
                    or np.linalg.norm(wrong-(other[:2]*scale+rival_delta)) > .55*distance
                    or not _matches_own_surface(images[side], images[1], xy, point, wrong)):
                break
            anchors.append(point)
        if len(anchors) == 2 and np.linalg.norm(anchors[0]-anchors[1]) < max(2., .012*height):
            recovered[joint, :2] = np.mean(anchors, axis=0)/scale
            recovered[joint, 2] = min(.85, *primary[[0, 2], joint, 2], *secondary[[0, 2], joint, 2])
    return recovered


def _surface_vote(point, opposite, radius, flow, roundtrip, texture):
    """Median motion of the visible texture closer to this side of the body."""
    h, w = texture.shape
    x, y = point
    x0, x1 = max(0, int(x-radius)), min(w, int(x+radius+2))
    y0, y1 = max(0, int(y-radius)), min(h, int(y+radius+2))
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    distance = (xx-x)**2 + (yy-y)**2
    mask = distance <= radius**2
    if opposite is not None and np.linalg.norm(opposite-point) > max(4, .7*radius):
        mask &= distance < .87*((xx-opposite[0])**2+(yy-opposite[1])**2)
    region = np.s_[y0:y1, x0:x1]
    valid = mask & (roundtrip[region] < 1.45) & (texture[region] >= 4.4)
    if valid.sum() < max(12, .13*mask.sum()):
        return None
    moves = flow[region][valid]
    delta = np.median(moves, axis=0)
    spread = np.percentile(np.linalg.norm(moves-delta, axis=1), 75)
    if spread > max(2.7, .21*np.linalg.norm(delta)):
        return None
    return delta, float(valid.sum()/mask.sum()), float(spread)


def visible_motion(images, sample, secondary, scale, *, engine):
    """Return independent surface velocities and corroborated absolute point repairs.

    The decoded picture is at most 480 pixels wide. The return values use the
    detector's coordinate system. A measured velocity alone never sets a wrist.
    """
    import cv2

    a, b = images
    prev, cur = sample.copy()
    prev[:, :2] *= scale
    cur[:, :2] *= scale
    ids = [j for j in _PARENT if min(prev[j,2],cur[j,2]) >= .5
           and np.isfinite((prev[j],cur[j])).all()]
    velocities = np.full((17,2),np.nan,dtype=np.float32)
    repairs = np.zeros_like(cur)
    if not ids:
        return velocities, repairs
    fw = engine.calc(a,b,None)
    rev = engine.calc(b,a,None)
    yy,xx = np.indices(a.shape,dtype=np.float32)
    inv = cv2.remap(rev,xx+fw[:,:,0],yy+fw[:,:,1],cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,borderValue=(100.,100.))
    roundtrip = np.linalg.norm(fw+inv,axis=2)
    pixels = a.astype(np.float32)
    mean = cv2.boxFilter(pixels,-1,(9,9))
    texture = np.sqrt(np.maximum(0,cv2.boxFilter(pixels*pixels,-1,(9,9))-mean*mean))
    votes = {}
    for joint in ids:
        pos = prev[joint,:2]
        parent = prev[_PARENT[joint]]
        known_parent = parent[2]>=.42 and np.isfinite(parent).all()
        if not known_parent and (joint not in (9,10) or min(prev[joint,2],cur[joint,2])<.65):
            continue
        other = _OPPOSITE[joint]
        rival = prev[other,:2] if prev[other,2] >= .42 else None
        limb = pos-parent[:2] if known_parent else np.zeros(2)
        radius = int(np.clip(.22*np.linalg.norm(limb),5,21)) if known_parent else 8
        vote = _surface_vote(pos,rival,radius,fw,roundtrip,texture)
        if vote is None:
            # A cropped wrist may have almost no reliable texture at its centre.
            # Require two distinct patches along the same forearm to agree.
            limb *= min(1.,65./max(1.,np.linalg.norm(limb)))
            shifts = [k*limb for k in (-.22,-.10,.12,.22)] if known_parent else []
            edge_distances = (pos[0],a.shape[1]-1-pos[0],pos[1],a.shape[0]-1-pos[1])
            edge = int(np.argmin(edge_distances))
            if joint in (9,10) and 0 <= edge_distances[edge] < 16:
                inward = np.array(((1,0),(-1,0),(0,1),(0,-1)))[edge]
                shifts.extend(k*inward for k in (8.,15.,22.,28.))
            alternatives = [(v,p) for p in shifts if (v:=_surface_vote(
                pos+p,rival,max(5,min(10,radius)),fw,roundtrip,texture)) is not None]
            for i,(first,offset) in enumerate(alternatives):
                matches = [v for v,p in alternatives[i+1:] if np.linalg.norm(p-offset)>=4
                           and np.linalg.norm(v[0]-first[0]) < max(1.7,.18*np.linalg.norm(first[0]))]
                if matches:
                    vote = (np.median([first[0],matches[0][0]],axis=0),
                            min(first[1],matches[0][1]),max(first[2],matches[0][2]))
                    break
        if vote is not None:
            votes[joint] = vote
            velocities[joint] = vote[0]/scale
    for joint,(delta,_,_) in votes.items():
        target = prev[joint,:2]+delta
        primary_error = np.linalg.norm(cur[joint,:2]-target)
        first, last = secondary[:,joint]
        if (min(first[2],last[2]) < .65 or not np.isfinite((first,last)).all()
                or np.linalg.norm(first[:2]*scale-prev[joint,:2]) > 2.5
                or primary_error < 4. or np.linalg.norm(last[:2]*scale-target) > min(2.4,.3*primary_error)):
            continue
        rival = _OPPOSITE[joint]
        if rival in votes and np.linalg.norm(target-prev[rival,:2]-votes[rival][0]) <= 4.:
            continue
        repairs[joint] = last
    return velocities, repairs


def motion_report(shot, actor, size, evidence, residual, first):
    """Compare the generated joint velocity with measured source texture on its own track."""
    size=np.asarray(size,dtype=float)
    projected=evidence[:,:,:2]+residual
    own_paths={Path(path) for path in (actor.get('raw'),*(s.get('path') for s in actor.get('raw_segments',()))) if path}
    poses=shot.get('verified_pose',{})
    errors=[]
    for witness in poses.values():
        body=witness.get('body_result')
        if not body or Path(body) not in own_paths or not witness.get('measured_surface_pairs'):
            continue
        try:
            with np.load(witness['path'],allow_pickle=False) as data:
                frames=data['frames']
                velocity=data['velocities']
                source=data['detector_xy']
                wh=data['size']
                if (frames.ndim!=1 or len(frames)<2 or not np.issubdtype(frames.dtype,np.integer)
                        or (np.diff(frames)<=0).any() or frames[0]<0 or frames[-1]>=len(evidence)
                        or wh.shape!=(2,) or (wh<=1).any()
                        or velocity.shape!=(len(frames),17,2) or source.shape!=velocity.shape):
                    continue
                scale=size/wh
                previous,now=frames[:-1],frames[1:]
                both=(evidence[previous,:,2]>=.65)&(evidence[now,:,2]>=.65)
                # A palm or another recovered actor can replace the original
                # anchor. Its projected speed cannot inherit this surface vote.
                origin=np.linalg.norm(evidence[previous,:,:2]-source[:-1]*scale,axis=2)
                valid=both & (origin<=max(2.,.015*size[1]))
                delta=projected[now]-projected[previous]-velocity[1:]*scale
                magnitude=np.linalg.norm(delta,axis=2)
                for i,j in np.argwhere(valid & np.isfinite(magnitude)):
                    errors.append((float(magnitude[i,j]),int(first+previous[i]),int(first+now[i]),int(j)))
        except (OSError,KeyError,ValueError,EOFError):
            continue
    if not errors:
        return {}
    threshold=max(1.5,.005*size[1])
    bad=sorted((e for e in errors if e[0]>threshold),reverse=True)
    return dict(measured_pairs=len(errors),over_tolerance=len(bad),threshold_px=round(threshold,3),
                p90_px=round(float(np.percentile([e[0] for e in errors],90)),3),
                examples=[dict(error_px=round(v,3),previous_frame=p,frame=f,joint=j) for v,p,f,j in bad[:8]])
