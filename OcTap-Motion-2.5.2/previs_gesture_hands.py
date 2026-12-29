"""Sparse palm and finger observations for cropped, free hands on existing rigs."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def _guides(points, size, fps, *, allow_resolved=False):
    if points is None or len(points) < max(9, .4*fps):
        return
    full = np.mean(points[:, 13:, 2].max(1)>.5)>.15
    if full and not allow_resolved:
        return
    for side in range(2):
        wrists = points[:, 9+side]
        valid = ((wrists[:, 2]>.52) & (points[:, 7+side, 2]>.4)
                 & (wrists[:, :2]>1).all(1) & (wrists[:, :2]<np.asarray(size)-1).all(1))
        if full:
            # Wide shots: require measured elbows and a large enough hand.
            # Body visibility alone says nothing about finger resolution.
            span=np.linalg.norm(points[:,5,:2]-points[:,6,:2],axis=1)
            forearm=np.linalg.norm(wrists[:,:2]-points[:,7+side,:2],axis=1)
            valid &= ((points[:,5:7,2].min(axis=1)>.55) & (span>=86) &
                      (forearm>=51) & (forearm<=1.75*span) & (wrists[:,2]>.65))
        if valid.sum()<max(7,.26*fps):
            continue
        moves = np.linalg.norm(np.ptp(wrists[valid, :2], axis=0))>=.16*size[1]
        if not moves and (not allow_resolved or
                np.median(np.linalg.norm(wrists[valid,:2]-points[valid,7+side,:2],axis=1))<76):
            continue
        for i in np.flatnonzero(valid):
            if full and i % max(1,round(fps/15)):
                continue
            if np.isfinite(points[i]).all():
                yield int(i), side, points[i].round(3).tolist()


def _assign_hands(rows, guides):
    """Only one wrist may own a landmark observation on a source exposure."""
    from collections import defaultdict
    source=defaultdict(dict)
    for tick,key,side,body in guides:
        p=np.asarray(body)
        for i in (0,1):
            if p[9+i,2]>.4:
                source[tick][key,i]=p[9+i,:2]
    kept=defaultdict(list)
    for row in sorted(rows,key=lambda r:-r[3]):
        key,tick,side,score,point,_=row
        wrists=source[tick]
        target=wrists.get((key,side))
        if target is None:
            continue
        xy=np.asarray(point)
        d=np.linalg.norm(xy-target)
        if any(np.linalg.norm(xy-other)<=d+max(4.,.15*d)
               for slot,other in wrists.items() if slot!=(key,side)):
            continue
        if any(np.linalg.norm(xy-other[4])<7. for other in kept[tick]):
            continue
        kept[tick].append(row)
    return [row for tick in sorted(kept) for row in kept[tick]]


def _detect(mp, detector, frame, body, side):
    import cv2
    from finger_worker import accept_wrist
    wrist = body[9+side, :2]
    arm = wrist-body[7+side, :2]
    span = np.linalg.norm(body[5, :2]-body[6, :2]) if body[5:7, 2].min()>.35 else 0.
    scale = max(48, np.linalg.norm(arm)*1.8, min(span*1.38, frame.shape[0]*.85))
    for factor in (1., 1.55, .76):
        width = int(round(scale*factor))
        start = np.rint(wrist+.16*arm-width/2).astype(int)
        end = np.minimum(start+width, frame.shape[1::-1])
        lo = np.maximum(start, 0)
        if min(end-lo)<32:
            continue
        patch = frame[lo[1]:end[1], lo[0]:end[0]]
        pad = lo-start
        stop = start+width-end
        crop = cv2.copyMakeBorder(patch, pad[1], stop[1], pad[0], stop[0], cv2.BORDER_CONSTANT)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        if not result.hand_world_landmarks:
            continue
        pixel = np.array([(p.x, p.y) for p in result.hand_landmarks[0]])*width+start
        world = np.array([(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]])
        if not np.isfinite(world).all() or not np.isfinite(pixel).all():
            continue
        ok, score = accept_wrist(pixel[0], body, side, (0, 0, scale))
        palm = pixel[[5, 9, 13, 17]].mean(0)-pixel[0]
        reach = np.linalg.norm(palm)
        if not ok or reach<6 or reach>.5*scale or np.dot(palm, arm)<-.72*reach*np.linalg.norm(arm):
            continue
        if ((pixel>=0)&(pixel<frame.shape[1::-1])).all(1).sum()<14:
            continue
        return [round(score, 3), pixel[0].round(1).tolist(), world.round(5).tolist()]


def _run(job):
    import cv2
    import mediapipe as mp
    from finger_worker import offline, hand_model_buffer, hand_landmarker_options
    options = hand_landmarker_options(mp, hand_model_buffer(job['model']))
    cap = cv2.VideoCapture(job['video'])
    rows = []
    try:
        with offline(), mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            index = -1
            for i, key, side, guide in sorted(job['guides']):
                while index<i:
                    if not cap.grab():
                        return rows
                    index += 1
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                item = _detect(mp, detector, frame, np.array(guide), side)
                if item:
                    rows.append([key, i, side, *item])
    finally:
        cap.release()
    return rows


def prepare(data, folder, cancel, retake=None):
    if not any(data.get('cast_signature', ())) or not data.get('source') or data.get('fast_mode'):
        return
    try:
        from . import hand_runtime, previs_source_joints
    except ImportError:
        import hand_runtime, previs_source_joints
    python, model = hand_runtime.python_path(), hand_runtime.model_path()
    if not python.is_file() or not model.is_file():
        return
    size = data['width'], data['height']
    actors, guides = [], []
    for shot in data['shots']:
        if (retake is not None and str(retake)!=str(shot['id'])) or any(
                shot.get(k) for k in ('held_props', 'contact_groups', 'grasp_segments')):
            continue
        resolved = len(shot['actors']) in (1,2)
        for actor in shot['actors']:
            if actor.get('hand_supports'):
                continue
            cancel()
            points = previs_source_joints.observations(shot, actor, size, data['fps'])
            actor.pop('gesture_hands', None)
            guides.extend((shot['first']+i, len(actors), side, p)
                          for i, side, p in _guides(points, size, data['fps'],allow_resolved=resolved))
            actors.append((actor, shot['first']))
    if not guides:
        return
    with tempfile.TemporaryDirectory(dir=folder, prefix='free-hands-') as tmp:
        job, out = Path(tmp)/'job.json', Path(tmp)/'rows.json'
        job.write_text(json.dumps(dict(video=data['source'], model=str(model), guides=guides)), 'utf8')
        with (Path(folder)/'gesture-hands.log').open('ab') as log:
            process = subprocess.Popen([str(python), '-E', '-s', '-B', str(Path(__file__).resolve()),
                                        str(job), str(out)], cwd=tmp, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            try:
                while process.poll() is None:
                    cancel()
                    try:
                        process.wait(timeout=.3)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if process.returncode or not out.is_file():
            return
        for key, tick, side, score, wrist, points in _assign_hands(json.loads(out.read_bytes()),guides):
            actor, start = actors[key]
            actor.setdefault('gesture_hands', []).append([tick-start, side, score, wrist, points])


if __name__ == '__main__':
    import sys
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    Path(sys.argv[2]).write_text(json.dumps(_run(json.loads(Path(sys.argv[1]).read_bytes()))), 'utf8')


def _unit(v):
    return v / max(1.e-8, np.linalg.norm(v))


def _basis(front, across):
    x = _unit(front)
    z = _unit(np.cross(x, across))
    return np.column_stack((x, np.cross(z, x), z))


def _track(rows, indices, side, fps, *, direct=None):
    # Interpolate within the current actor run only. Decay to the original
    # hand pose outside evidence, including long stretches of occlusion.
    valid = {}
    for tick, which, score, _wrist, world in rows:
        if which!=side or not indices[0]<=tick<=indices[-1] or score<.28:
            continue
        p = np.asarray(world, dtype=float)
        if p.shape!=(21,3) or not np.isfinite(p).all():
            continue
        p = p-p[0]
        span = np.linalg.norm(p[9])
        if .028<span<.16 and np.linalg.norm(np.cross(p[9],p[5]-p[17]))>.00028:
            valid[int(tick-indices[0])] = p
            if direct is not None and score >= .55:
                direct.append(int(tick))
    if len(valid)<max(4, .16*fps):
        return {}
    times = sorted(valid)
    gap = max(2, round(.18*fps))
    filled = {}
    for a,b in zip(times,times[1:]):
        if b-a<=gap+1:
            for j in range(a,b+1):
                filled[j] = ((b-j)*valid[a]+(j-a)*valid[b])/(b-a)
    samples = {}
    ease = max(2, round(.1*fps))
    for t in range(len(indices)):
        neighbourhood = [(d,filled[t+d]) for d in range(-ease,ease+1) if t+d in filled]
        if not neighbourhood:
            continue
        closest = min(abs(d) for d,p in neighbourhood)
        weight = 1-closest/(ease+1)
        values = np.array([p for d,p in neighbourhood])
        weights = np.array([np.exp(-.5*(d/max(1., fps*.035))**2) for d,p in neighbourhood])
        # Robust local weighting suppresses a single flipped palm in motion blur.
        if len(values)>=3:
            deviation = np.linalg.norm(values[:,9]-np.median(values[:,9],axis=0),axis=1)
            weights *= np.minimum(1., .044/np.maximum(1.e-6, deviation))
        p = np.average(values,axis=0,weights=weights)
        if np.linalg.norm(np.cross(p[9],p[5]-p[17]))>.00015:
            samples[t] = p, weight
    return samples


def _accents(body, side, height, fps):
    """A repeated fast fall from a high wrist to elbow level can foreshorten
    the hand to a few pixels. Keep the downbeat instead of averaging in the
    open, upright palm of the next upswing."""
    wrist, elbow = body[:,9+side], body[:,7+side]
    span = max(3,round(.27*fps))
    w = np.zeros(len(body))
    beats = []
    for i in range(span,len(body)-1):
        j = i-span+int(np.argmin(wrist[i-span:i,1]))
        dy = wrist[i,1]-wrist[j,1]
        if (dy<.185*height or wrist[i,1]<elbow[i,1]-.105*height
            or abs(wrist[i,0]-wrist[j,0])>.68*dy or np.min(wrist[j:i+1,2])<.55
            or elbow[i,2]<.52 or wrist[i,1]<max(wrist[i-1,1],wrist[i+1,1])):
            continue
        beats.append(i)
    for i in beats:
        if any(.15*fps<abs(i-b)<.62*fps for b in beats):
            w = np.maximum(w,np.exp(-.5*((np.arange(len(body))-i)/(.078*fps))**2))
    # Follow through at elbow height until the next definite lift.
    carry = 0.
    for i in range(len(w)):
        if w[i]>.85:
            carry = 1.
        if carry:
            low = np.clip((wrist[i,1]-elbow[i,1]+.14*height)/(.115*height),0.,1.)
            if low==0 or wrist[i,2]<.55:
                carry = 0.
            w[i] = max(w[i],1.0*carry*low)
            carry *= np.exp(-1./(1.85*fps))
    return w


def _profile(result, body, cameras, height, fps):
    from .previs_custom_reach import turn
    # Only correct a clearly visible change of side. Do not invent gaze or
    # straighten a face obscured by a hand.
    nose, ear_l, ear_r = body[:,0],body[:,3],body[:,4]
    across = ear_l[:,:2]-ear_r[:,:2]
    span = np.maximum(1.,np.linalg.norm(across,axis=1))
    good = ((body[:,:3,2].min(1)>.67)&(body[:,3:5,2].min(1)>.42)
            &(span>.095*height)&(across[:,0]>.9*span))
    offset = np.sum((nose[:,:2]-(ear_l[:,:2]+ear_r[:,:2])*.5)*across,axis=1)/span**2
    if not np.any(good&(offset>.18)) or not np.any(good&(offset<-.18)):
        return
    front = np.einsum('tji,tj->ti',cameras[:,:3,:3],result[:,15,:,2])
    angle = np.arctan2(front[:,0],front[:,2])
    goal = np.clip(2.52*offset,-1.06,1.06)
    strength = np.clip((abs(offset)-.2)/.135,0,1)*good*(abs(angle)<1.26)
    delta = np.clip(goal-angle,-.65,.65)*strength
    radius = max(1,round(fps*.065))
    kernel = np.hanning(2*radius+3)[1:-1]
    smooth = np.convolve(np.pad(delta,radius,mode='edge'),kernel/kernel.sum(),'valid')
    result[:,15] = turn(cameras[:,:3,1],smooth) @ result[:,15]


def _clearance(result, roots, rest, cameras, side, track, fps):
    """Bring a wrist in front of the face when it crosses the head projection.
    The elbow is fixed. Turn the forearm instead of stretching either link."""
    from .previs_deck_contact import _positions
    from .previs_custom_reach import turn
    xyz = _positions(result,roots,rest)
    hand, elbow = 20+side,18+side
    gap = xyz[:,hand]-xyz[:,15]
    up = cameras[:,:3,1]
    gap -= up*.075
    arm = xyz[:,hand]-xyz[:,elbow]
    length = np.linalg.norm(arm,axis=1)
    view = cameras[:,:3,2]
    z = np.sum(gap*view,axis=1)
    radial = np.linalg.norm(gap-z[:,None]*view,axis=1)
    near = np.clip((.282-radial)/.1,0.,1.)
    axis = np.cross(arm,view)
    free = np.linalg.norm(axis,axis=1)
    offset = np.clip((.248-z)/np.maximum(.05,free),0.,.48)
    samples = np.array([track[t][1] if t in track else 0. for t in range(len(z))])
    delta = near * offset * samples * (z>-.04)*np.clip(free/.08,0.,1.)
    span = max(1,round(.09*fps))
    kernel = np.hanning(2*span+3)[1:-1]
    delta = np.convolve(np.pad(delta,span,mode='edge'),kernel/kernel.sum(),'valid')
    shift = turn(axis/np.maximum(free[:,None],1.e-6),delta)
    for index in (elbow,hand,hand+2):
        result[:,index] = shift @ result[:,index]
    return (shift @ (arm/np.maximum(length[:,None],1.e-6))[:,:,None])[:,:,0]


def _limit_turns(out, left, right, limit, share=None):
    """Distribute excess rotation on the shortest quaternion arc."""
    for _ in range(12 if share is None else 24):
        dots = np.einsum('ij,ij->i',out[left],out[right])
        angles = 2*np.arccos(np.clip(abs(dots),0.,1.))
        ids = np.flatnonzero(angles>limit+.0001)
        if not len(ids):
            break
        for i in ids:
            j,k = left[i],right[i]
            a,b = out[j].copy(),out[k].copy()
            dot = a@b
            angle = np.arccos(abs(dot))
            if 2*angle<=limit:
                continue
            shift = (angle-.5*limit)*(.5 if share is None else share[i])
            other = angle-.5*limit-shift
            divisor = np.sin(angle)
            sign = -1. if dot<0 else 1.
            if shift:
                out[j] = a*(np.sin(angle-shift)/divisor)+b*(sign*np.sin(shift)/divisor)
            if other:
                out[k] = b*(np.sin(angle-other)/divisor)+a*(sign*np.sin(other)/divisor)


def _slew(values, valid, fps, *, indices=None, repeats=()):
    """Share palm turns between successive distinct exposures of this actor."""
    out = np.array(values, dtype=float, copy=True)
    limit = np.deg2rad(35.)*30./max(1.,fps)
    ticks = np.arange(len(out)) if indices is None else np.asarray(indices)
    adjacent = np.diff(ticks)==1
    # First follow the measured arc. Dropping intermediate samples up
    # front can reverse the shortest arc when a palm turns nearly 180°.
    pairs = np.flatnonzero(valid[1:] & valid[:-1] & adjacent)
    _limit_turns(out,pairs,pairs+1,limit)
    held = np.isin(ticks,repeats)
    if len(held):
        held[0] = False
        held[1:] &= adjacent
    if not held.any():
        return out

    # hold_curves later copies the whole pose, camera included. A held
    # image cannot absorb any turn to the next distinct exposure.
    visible = np.flatnonzero(~held)
    left, right = visible[:-1],visible[1:]
    allowed = valid[left] & valid[right]
    for i in np.flatnonzero(right-left>1):
        a,b = left[i],right[i]
        # A fade can start on a held image. Anchor its unseen neighbour
        # without editing that pose or interpolating through a missing run.
        allowed[i] = ((valid[a] or valid[b]) and valid[a+1:b].all()
                          or (valid[a] != valid[b] and not valid[a+1:b].any()))
    allowed &= ticks[right]-ticks[left]==right-left
    # Preserve longer displayed poses by moving the shorter one more.
    duration = np.diff(np.r_[visible,len(out)])
    share = duration[1:]/(duration[1:]+duration[:-1])
    share[~valid[left]] = 0.
    share[~valid[right]] = 1.
    _limit_turns(out,left[allowed],right[allowed],limit,share[allowed])
    owner = np.maximum.accumulate(np.where(held,0,np.arange(len(held))))
    fill = valid & held
    out[fill] = out[owner[fill]]
    return out


def _proximal(direction, normal, forward):
    """Keep a non-thumb knuckle from folding toward the back of the palm."""
    length = np.linalg.norm(direction)
    depth = float(direction @ normal)
    if depth >= -.12*length:
        return direction
    # Reject backward flexion without turning the lost angle into a large
    # lateral spread when the measured knuckle points almost at the camera.
    front = _unit(forward-normal*(forward @ normal))
    width = np.cross(front, normal)
    spread = float(direction @ width)/length
    return length*(front + width*np.clip(spread,-.18,.18) - .12*normal)


def fit(rig, rows, indices, matrices, cameras, fps, channels, body, height, roots, rest_points,
        *, repeats=()):
    """Align the measured palm plane and swing only mapped, existing digits."""
    from mathutils import Matrix, Quaternion, Vector
    from . import base_bodies, characters
    mapping = characters.auto_mapping(rig, fill_missing=True)
    bones = rig.data.bones
    result = matrices.copy()
    for side,label in enumerate(('left','right')):
        direct = []
        track = _track(rows, indices, side, fps, direct=direct)
        if not track:
            continue
        from . import previs_digit_clearance
        collapsed = previs_digit_clearance._collapsed(rows, direct, side, indices, repeats, fps)
        parent = bones[label+'_hand']
        parts = [[bones.get(mapping.get(f'{label}_{key}_{j}','')) for j in range(1,4)]
                 for key in ('thumb','index','middle','ring','pinky')]
        tips = [chain[0] for chain in parts[1:]]
        if not all(tips) or not all(parent in b.parent_recursive for b in tips):
            continue
        knuckles = np.array([b.head_local[:] for b in tips])-np.array(parent.head_local)
        if np.linalg.norm(np.cross(knuckles.mean(0),knuckles[0]-knuckles[3]))<.00025:
            continue
        rest = _basis(knuckles.mean(0),knuckles[0]-knuckles[3])
        hand = 20+side
        beats = _accents(body,side,height,fps)
        forearm = _clearance(result,roots,rest_points,cameras,side,track,fps)
        for t,(p,weight) in track.items():
            palm = p[[5,9,13,17]].mean(0)
            basis = _basis(palm,p[5]-p[17])
            accent = beats[t]
            if accent>.02:
                aimed = _basis(np.array([.20 if side else -.20,.55,-1.]), np.array([0.,-1.,0.]))
                # Use the screen-down axis of the moving stroke, keep the
                # wrist neutral and the fingers together at peak speed.
                axis = Matrix(basis).to_quaternion()
                basis = np.array(axis.slerp(Matrix(aimed).to_quaternion(),float(.97*accent)).to_matrix())
            observed = cameras[t,:3,:3] @ np.diag([1.,-1.,-1.]) @ basis
            # A single foreshortened hand frequently comes back mirrored
            # in depth. Keep the metacarpals within a natural wrist cone.
            axis = Vector(forearm[t])
            correction = Vector(observed[:,0]).rotation_difference(axis)
            limit = .89-.14*accent
            if correction.angle>limit:
                observed = np.array(Quaternion().slerp(correction,1-limit/correction.angle).to_matrix()) @ observed
            desired = observed @ rest.T @ base_bodies.MODEL_TO_BODY
            original = Matrix(result[t,hand]).to_quaternion()
            q = original.slerp(Matrix(desired).to_quaternion(),weight)
            result[t,hand] = np.asarray(q.to_matrix())
            result[t,hand+2] = result[t,hand]
            for k,chain in enumerate(parts):
                transform = rest @ basis.T
                for j,b in enumerate(chain):
                    if (not b or b.name in base_bodies.NAMES or not b.use_deform
                        or (j and b.parent!=chain[j-1]) or (not j and parent not in b.parent_recursive)):
                        break
                    start = 1+4*k+j
                    direction = transform @ (p[start+1]-p[start])
                    if np.linalg.norm(direction)<.004:
                        break
                    axis = np.array(b.matrix_local.to_3x3())
                    if k and not j:
                        direction = _proximal(direction, rest[:,2]*(-1 if side else 1), axis[:,1])
                    local = Vector(axis.T @ direction)
                    swing = Vector((0,1,0)).rotation_difference(local)
                    # Keep bends plausible when the bases are edge-on. Avoid
                    # sideways folding of the middle and distal phalanges.
                    limit = (.68 if k==0 else .66) if j==0 else .72
                    if j and k:
                        curl = axis.T @ (rest[:,2]*(-1 if side else 1))
                        bend = np.arctan2(local.dot(Vector(curl)),local.y)
                        hinge = Vector((0,1,0)).cross(Vector(curl))
                        if hinge.length>.2:
                            swing = Quaternion(hinge,float(np.clip(bend,-.06,limit)))
                    swing = Quaternion().slerp(swing, min(1.,limit/max(.001,swing.angle))*weight*(1-.84*accent)*(.72 if j else 1.))
                    if b.name not in channels:
                        channels[b.name] = np.tile([0.,0.,0.,1.,0.,0.,0.,1.,1.,1.],(len(indices),1))
                    channels[b.name][t,3:7] = tuple(swing)
                    transform = axis @ np.array(swing.to_matrix()).T @ axis.T @ transform
        active = np.array([i in track for i in range(len(indices))])
        for chain in parts[1:]:
            for bone in chain:
                if bone and bone.name in channels:
                    values = channels[bone.name][:,3:7]
                    values[:] = _slew(values,active,fps,indices=indices,repeats=repeats)
        # Free hands only. The earlier measured pose remains authoritative for
        # incompletely weighted, pinched or untracked finger chains.
        previs_digit_clearance.separate(rig, parts, channels, track, indices, fps, repeats, _slew,
                                        direct=direct, collapsed=collapsed)
        raw = np.array([tuple(Matrix(m).to_quaternion()) for m in result[:,hand]])
        stable = _slew(raw,active,fps,indices=indices,repeats=repeats)
        for t in np.flatnonzero(np.linalg.norm(stable-raw,axis=1)>1.e-6):
            value = np.array(Quaternion(stable[t]).to_matrix())
            # Preserve the anatomical wrist cone after sharing a rotation.
            front = value @ base_bodies.MODEL_TO_BODY.T @ rest[:,0]
            correction = Vector(front).rotation_difference(Vector(forearm[t]))
            limit = .89-.14*beats[t]
            if correction.angle>limit:
                value = np.array(Quaternion().slerp(correction,1-limit/correction.angle).to_matrix()) @ value
            result[t,hand] = result[t,hand+2] = value
        rig['octap_'+label+'_palm_samples'] = len(track)
    if channels:
        _profile(result,body,cameras,height,fps)
    return result
