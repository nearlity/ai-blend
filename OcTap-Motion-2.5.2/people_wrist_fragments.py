"""Retain a measured lower wrist crop separately from independent people."""
import hashlib
from pathlib import Path
import re
from zipfile import BadZipFile
import numpy as np

KEY = 'nested_wrist_observations'
_ERRORS = (OSError, TypeError, KeyError, ValueError, IndexError, AttributeError, EOFError, BadZipFile)


def _pose(person, manifest):
    if person.get('pose_source') != 'vitpose_h_full_frame':
        raise ValueError('No full-frame wrist measurements')
    path = Path(person['pose_observations'])
    if (path.parent.resolve() != Path(manifest['prepared']).parent.resolve()
            or path.name != 'person-' + str(person['id']) + '-source-pose.npz'):
        raise ValueError('Not a native shot observation')
    count = manifest['frames']
    with np.load(path, allow_pickle=False) as a:
        p = a['keypoints']
        ok = a['measured_joints']
        kinds = a['kind_names'][a['observation_kind']]
        if (p.shape != (count, 17, 3) or not np.isfinite(p).all()
                or ok.shape != p.shape[:2] or kinds.shape != (count,)
                or not np.array_equal(a['decoded_source_frames'], manifest['decoded_source_frames'])):
            raise ValueError('Invalid source pose clock')
        return p, (kinds == 'measured') & ok.all(axis=1)


def _inside(p, boxes):
    xy = p[..., :2]
    return ((p[..., 2] >= .5) & (xy >= boxes[:, None, :2]).all(2)
            & (xy <= boxes[:, None, 2:]).all(2))


def _boxes(person, n):
    if __package__:
        from .people_contact_groups import _track_arrays
    else:
        from people_contact_groups import _track_arrays
    return _track_arrays(person, n)


def _body_rejection(crop, boxes):
    # Even one confident head/shoulder, a torso anchor or an independent
    # linked leg inside the detector record can belong to a smaller rider.
    inside = _inside(crop, boxes)
    strong = inside & (crop[:, :, 2] >= .60)
    return (inside[:, :7].any() or strong[:, 11:13].any()
            or (strong[:, 11:15] & strong[:, 13:17]).any()
            or (inside[:, 11:13] & inside[:, 15:17]).any())


def has_independent_body(track, manifest):
    """A clipped passenger may have been masked by the larger driver's box."""
    if not track.get('pose_observations'):
        return False
    try:
        points, direct = _pose(track, manifest)
        boxes, seen = _boxes(track, manifest['frames'])
        if not seen.any() or not direct[seen].all():
            return True
        return bool(_body_rejection(points[seen], boxes[seen]))
    except _ERRORS:
        return True


def _evidence(inner, outer, other, tracks, history, w, h, fps):
    box, seen, crop, direct = tracks[inner]
    big, here, driver, measured = tracks[outer]
    far, there, extra, independent = tracks[other]
    if (not here.all() or not there.all() or not measured.all() or not independent.all()
            or not np.array_equal(seen, direct) or seen.sum() < .6*fps or seen.sum() > .3*len(seen)):
        return None
    ix = np.array(sorted(history[inner]), dtype=int)
    if (len(ix) < seen.sum() or seen.sum() < .90*len(ix) or len(ix) > .35*len(seen)
            or np.any(~np.isin(np.flatnonzero(seen), ix))):
        return None
    full = np.array([history[inner][i] for i in ix])
    if (full.shape != (len(ix),4) or not np.isfinite(full).all()
            or not np.allclose(full[seen[ix]], box[ix[seen[ix]]], atol=1., rtol=0.)):
        return None
    own = big[ix]
    delta = full[:, 2:]-full[:, :2]
    span = own[:, 2:]-own[:, :2]
    overlap = np.minimum(full[:, 2:], own[:, 2:])-np.maximum(full[:, :2], own[:, :2])
    if (not (delta > 0).all() or not (overlap > 0).all()
            or not (overlap.prod(1) >= .95*delta.prod(1)).all()
            or not (delta.prod(1) <= .30*span.prod(1)).all()
            or not (delta[:, 0] > 1.8*delta[:, 1]).all()
            or not (full[:, 1] > own[:, 1] + .55*span[:, 1]).all()
            or not _inside(driver[ix], full)[:, 9:11].all()
            or _inside(extra[ix], full)[:, 9:11].any()
            or _body_rejection(crop[ix], full)):
        return None
    # Near-border children and a temporarily cropped passenger may show a
    # different face just outside the short box. Reject unmatched upper joints.
    head = crop[ix,:7]
    upper = head[:,:,2] >= .5
    offsets = [np.linalg.norm(head[:,:,:2]-a[ix,:7,:2],axis=2) for a in (driver,extra)]
    if ((upper & (np.minimum(*offsets) > .08*delta[:,:1])).any()
            or (upper & (head[:,:,1] > full[:,1:2]-.25*delta[:,1:2])).any()):
        return None
    for xy, bounds in ((driver,big),(extra,far)):
        ok = _inside(xy, bounds)
        torso = ok[:, :5].any(1) & ok[:, 5:7].any(1)
        if not torso[ix].all() or torso.mean() < .9:
            return None
    # The complete, continuous anchor has two separated low wrists and an
    # extended arm. Another track's hands must not corroborate these pixels.
    anchor = driver[ix, 9:11]
    if ((anchor[..., 2] < .6).any() or
            not (np.linalg.norm(anchor[:,0,:2]-anchor[:,1,:2],axis=1) > .25*delta[:,0]).all()):
        return None
    ok = _inside(driver,big)
    signs = []
    for side in (0,1):
        valid = ok[:, 5+side] & ok[:, 9+side]
        if np.mean(valid) < .6:
            continue
        reach = driver[valid, 9+side, :2]-driver[valid, 5+side, :2]
        dx,dy = np.median(reach,axis=0)
        if abs(dx) > .25*w and dy > .12*h and np.median(driver[valid,9+side,1]) > .61*h:
            signs.append(int(np.sign(dx)))
    if len(set(signs)) != 1:
        return None
    raw = crop[ix,9:11]
    known = _inside(crop[ix], full)[:,9:11] & direct[ix,None]
    close = np.linalg.norm(raw[:,:,:2]-anchor[:,:,:2],axis=2) <= .06*delta[:,:1]
    if (known & ~close).any() or not known[seen[ix]].any(1).all():
        return None
    paired = known.all(1)
    # Require repeated independent stretches. Short detector-only islands
    # cannot say anything about wrists and may only reinforce the rectangle.
    if paired.sum() < .75*seen.sum():
        return None
    islands = np.split(np.arange(len(ix)),np.flatnonzero(np.diff(ix)>1)+1)
    both = 0
    for seg in islands:
        if not seen[ix[seg]].any() and len(seg) <= .20*fps:
            continue
        if not seen[ix[seg]].all() or not (paired[seg[1:]] & paired[seg[:-1]]).any():
            return None
        both += 1
    if both < 2:
        return None
    return dict(sign=signs[0], detections=len(ix), direct=int(seen.sum()),
                both=ix[paired].tolist(), single=ix[known.sum(1)==1].tolist(),
                box_only=ix[~seen[ix]].tolist(), lower_bound=float((overlap.prod(1)/delta.prod(1)).min()))


def _window(prepared, count, sign):
    # Same physical evidence as previs_driving_cabin, using the prepared shot
    # in the worker before Blender's camera and vehicle solves exist.
    import cv2
    if __package__:
        from .previs_driving_cabin import _window_edges
    else:
        from previs_driving_cabin import _window_edges
    frames = np.unique(np.linspace(.13*(count-1),.87*(count-1),5).astype(int))
    try:
        return _window_samples(cv2, prepared, frames, sign, _window_edges)
    except cv2.error:
        return False


def _window_samples(cv2, prepared, frames, sign, _window_edges):
    cap = cv2.VideoCapture(str(prepared))
    images = []
    try:
        for ix in frames:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(ix)):
                return False
            ok, image = cap.read()
            if not ok:
                return False
            gray = cv2.cvtColor(cv2.resize(image,(320,180),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            images.append(gray[:,::sign].astype(float))
    finally:
        cap.release()
    base = _window_edges(np.median(images,axis=0))
    def marks(m):
        return np.array([m['pillar_top'],m['pillar_top']+.65*m['pillar_slope'],m['sill']])
    return bool(base and sum(1 for row in images if (m := _window_edges(row))
                             and np.abs(marks(base)-marks(m)).max() < .055) >= 4)


def retain(manifest, history, job):
    """Split only the sole demonstrably nested crop of a two-person cabin."""
    try:
        people = manifest['tracks']
        count = manifest['frames']
        rate = manifest['fps']
        if (len(people) != 3 or manifest.get('contact_groups') or manifest.get('cut_frames')
                or job.get('motion_profile') != 'SIMPLIFIED' or job.get('block_model') != 'REFERENCE'
                or not job.get('include_blockout') or job.get('people_focus') != 'ALL'
                or any(job.get(k) for k in ('person_hints','preserve_existing_cast','fast_mode','retake_shot'))
                or any(job.get('cast_signature',[])) or job.get('pair_frame_count') != count
                or job.get('pair_shot_fps') != rate or not 12 <= rate <= 120 or len(history) != count
                or not np.array_equal(manifest.get('decoded_source_frames'),np.arange(count))):
            return manifest
        roles = job.get('world_cast',{}).get('entities',[])
        description = ' '.join(str(r.get('description','')).casefold() for r in roles)
        if (len(roles) != 2 or not re.search(r'\b(driver|driving|steering)\b|驾驶|开车',description)
                or re.search(r'\b(child|boy|girl|kid|baby|infant|passenger|toddler)\b|儿童|孩子|小孩|婴儿|乘客',description)):
            return manifest
        native = {str(t['id']): t for t in people}
        if (len(native) != 3 or any(t.get('source_ids') != [k] or t.get('role_type')
                or t.get('contact_pair_view') or t.get('edge_observations') or t.get('contact_mask')
                or t.get(KEY) for k,t in native.items())):
            return manifest
        boxes = {k:{} for k in native}
        for i, rows in enumerate(history):
            for row in rows:
                k = str(row['id'])
                if k not in boxes or i in boxes[k] or row.get('recovery'):
                    return manifest
                boxes[k][i] = row['box']
        if any(len(boxes[k]) != t['observed_frames'] for k,t in native.items()):
            return manifest
        small = [k for k in native if len(boxes[k]) < count]
        if len(small) != 1:
            return manifest
        inner = small[0]
        tracks = {k:(*_boxes(t,count),*_pose(t,manifest)) for k,t in native.items()}
        others = [k for k in native if k != inner]
        accepted = {}
        for a,b in (others,others[::-1]):
            proof = _evidence(inner,a,b,tracks,boxes,manifest['width'],manifest['height'],rate)
            if proof:
                accepted[a] = proof
        if len(accepted) != 1:
            return manifest
        owner, proof = next(iter(accepted.items()))
        try:
            if not _window(manifest['prepared'], count, proof['sign']):
                return manifest
        except (ImportError, RuntimeError):
            return manifest
        track = native[inner]
        events = manifest.get('overlap_events',[])
        record = dict(track=track, owner=owner, proof=proof,
                      sha256=hashlib.sha256(Path(track['pose_observations']).read_bytes()).hexdigest(),
                      overlap_events=[e for e in events if inner in e['members']])
        updated = [dict(t,**{KEY:record}) if k==owner else t
                   for k,t in native.items() if k!=inner]
        return dict(manifest,tracks=updated,overlap_events=[e for e in events if inner not in e['members']])
    except _ERRORS:
        return manifest


def sample(record, manifest, start, rects, count, fps):
    """Read auxiliary evidence only at its own measured, non-interpolated ticks."""
    if (rects is None or manifest.get('frames') != count or manifest.get('fps') != fps
            or not np.array_equal(manifest.get('decoded_source_frames'), np.arange(count))):
        return None
    try:
        track = record['track']
        points, direct = _pose(track, manifest)
        if hashlib.sha256(Path(track['pose_observations']).read_bytes()).hexdigest() != record['sha256']:
            return None
        if start < 0 or start + len(rects) > count:
            return None
        f = np.arange(start,start+len(rects))
        p = points[f].copy()
        good = _inside(p, rects) & direct[f,None]
        good &= ((p[:,:,:2] > 1).all(2) & (p[:,:,:2] < np.array([manifest['width'],manifest['height']])-2).all(2))
        return f, f, p, good
    except _ERRORS:
        return None

