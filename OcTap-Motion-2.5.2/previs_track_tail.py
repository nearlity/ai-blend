"""Extend a truncated close-up only while the same observed face remains visible."""
from pathlib import Path
import pickle

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

try:
    from . import motion_smplx, previs_geometry as geometry, previs_support
    from .storage import read_json
except ImportError:
    import motion_smplx, previs_geometry as geometry, previs_support
    from storage import read_json


def _face_path(video, anchor, end, eyes, fps, cancel):
    """Require repeated face detections consistent with the actor's last eye patch."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, anchor)
        ok, image = cap.read()
        if not ok:return None
        h, w = image.shape[:2]
        scale = min(1., 768 / w)
        size = (round(w * scale), round(h * scale))
        def gray(image):
            return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
        pos = eyes.mean(axis=0) * scale
        span = np.linalg.norm(eyes[0] - eyes[1]) * scale
        side = round(2 * span)
        template = cv2.getRectSubPix(gray(image), (side, side), pos.astype('float32'))
        if template.std() < 13:return None
        classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if classifier.empty():return None
        hits = {anchor: pos.copy()}
        for frame in range(anchor + 1, end):
            cancel()
            ok, image = cap.read()
            if not ok:return None
            img = gray(image)
            elapsed = frame - max(hits)
            if elapsed > max(4, round(.22 * fps)):return None
            candidates = []
            # The eye patch and motion gate distinguish this actor from nearby
            # faces, even for people wearing the same colours.
            for x, y, fw, fh in classifier.detectMultiScale(img, 1.09, 3, minSize=(max(24, round(1.5 * span)),) * 2):
                center = np.array([x + fw * .5, y + fh * .41])
                if not 1.65 * span < fw < 5.8 * span:continue
                gate = span * (.8 + .5 * elapsed)
                if np.linalg.norm(center - pos) > gate + .22 * fw:continue
                radius = round(.21 * fw)
                best = -1.
                for factor in (.8, 1., 1.2):
                    s = round(fw * .66 * factor)
                    patch = cv2.getRectSubPix(img, (s + 2 * radius,) * 2, center.astype('float32'))
                    scores = cv2.matchTemplate(patch, cv2.resize(template, (s,s)), cv2.TM_CCOEFF_NORMED)
                    _, score, _, offset = cv2.minMaxLoc(scores)
                    if score > best:
                        best, point = score, center + np.array(offset) - radius
                if best > .55 and np.linalg.norm(point - pos) <= gate:
                    candidates.append((best, point))
            if not candidates:continue
            candidates.sort(key=lambda item: -item[0])
            score, point = candidates[0]
            if any(score - other < .07 and np.linalg.norm(point - q) > span
                   for other, q in candidates[1:]):continue
            hits[frame] = pos = point
        if end - 1 not in hits:return None
        return hits, scale
    finally:
        cap.release()


def _extend(actor, shot, folder, data, track, output, cancel):
    source = Path(actor['data'])
    fps = data['fps']
    n = shot['end'] - shot['first']
    with np.load(source, allow_pickle=False) as archive:
        ix = archive['indices']
        if len(ix) < fps or not np.all(np.diff(ix) == 1):return
        last = int(ix[-1])
        remaining = n - last - 1
        if not 2 <= remaining <= round(.72 * fps):return
        bounds = actor.get('presence',{}).get('visible_range')
        if bounds and bounds[1] != last + 1:return
        if len(track['runs']) != 1:return
        run = track['runs'][0]
        rate = track['fps']
        box = np.median(run['boxes'][-max(3, round(.2 * rate)):], axis=0)
        w,h = data['width'],data['height']
        # This is a short, cropped foreground performance, not a distant
        # spectator or somebody already walking out through the image edge.
        if box[2]-box[0] < .22*w or box[3]-box[1] < .52*h:return
        if not .16*w < (box[0]+box[2])*.5 < .84*w:return
        if abs(run['end']/rate - (last+1)/fps) > .10:return
        try:
            evidence = motion_smplx.read_cache(actor['raw'])['kp2d']
        except (OSError, ValueError, KeyError, EOFError, RuntimeError, pickle.UnpicklingError):
            return
        with np.load(shot['camera'], allow_pickle=False) as camera:
            C = camera['camera_to_world']
            K = camera['intrinsics_frames'] if 'intrinsics_frames' in camera else np.broadcast_to(camera['intrinsics'], (n,3,3))
        with np.load(Path(__file__).with_name('base-bodies.npz')) as bodies:
            model = int(actor['kind'][-1]) - 1
            rest = bodies['joints'][model] @ geometry.MODEL_TO_BODY
            eye_offset = bodies['vertices'][model][[2800,6260]].mean(axis=0) @ geometry.MODEL_TO_BODY - rest[15]
        rot = archive['world_rotations']
        root = archive['root_positions']
        head = previs_support.joint_positions(rot,root,rest)[:,15] + rot[:,15] @ eye_offset
        basis = C[:,:3,:3] @ np.diag([1.,-1.,-1.])
        for ai in range(len(ix)-1, max(0,len(ix)-1-round(.36*fps)), -1):
            anchor = int(ix[ai])
            ei = round((anchor / fps - run['first'] / rate) * 30)
            if not 0 <= ei < len(evidence):continue
            face = evidence[ei,:3]
            eyes = face[1:,:2]
            center = eyes.mean(0)
            span = np.linalg.norm(eyes[0]-eyes[1])
            if face[:,2].min() < .58 or not .025*w < span < .16*w:continue
            if not (.08*w < center[0] < .92*w and .12*h < center[1] < .88*h):continue
            cam_head = (head[ai]-C[anchor,:3,3]) @ basis[anchor]
            projected = geometry.project(cam_head,K[anchor])
            if cam_head[2] <= .2 or np.linalg.norm(projected-center) > .90*span:continue
            trace = _face_path(folder/'input.mp4',anchor,n,eyes,fps,cancel)
            if trace is None:return
            hits, scale = trace
            if sum(i>last for i in hits) < max(3,.45*remaining):return
            break
        else:return
        frames = np.arange(anchor,n)
        points = np.array(list(hits.values())) / scale
        xy = np.column_stack([np.interp(frames,list(hits),axis) for axis in points.T])
        xy = gaussian_filter1d(median_filter(xy, size=(3,1),mode='nearest'), .85, axis=0,mode='nearest')
        xy += (projected-xy[0]) * np.exp(-(frames-anchor)[:,None]/max(.12*fps,1))
        # Pin the recovered head at the observed bearing, at its last reliable
        # depth. Keep the connected pose and only move it as one body.
        ray = (xy-K[frames,:2,2]) / K[frames][:,[0,1],[0,1]]
        target = C[frames,:3,3] + np.einsum('tij,tj->ti',basis[frames],np.c_[ray,np.ones(len(ray))]*cam_head[2])
        delta = target - head[ai]
        indices = np.arange(ix[0],n)
        lookup = np.minimum(np.arange(len(indices)),ai)
        pose = {}
        for key in archive.files:
            if key == 'indices':continue
            values = archive[key]
            pose[key] = values[lookup] if values.ndim and len(values)==len(ix) else values
        for k in ('root_positions','block_root_positions'):
            if k in pose:pose[k][ai:] += delta.astype(pose[k].dtype)
        pose['indices'] = indices.astype(ix.dtype)
    dest = Path(output)/f"shot-{int(shot['id']):02d}"/'tracked-tail'/source.name
    if dest.resolve()==source.resolve():raise ValueError('尾段修正需要独立输出目录')
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,**pose)
    actor['data'] = str(dest)
    presence = actor.setdefault('presence',{})
    start = presence.get('visible_range',[int(ix[0]),0])[0]
    presence['visible_range'] = [start,n]
    presence['tracked_tail'] = dict(source=str(source),anchor=anchor,previous_end=last+1,
                                    confirmed_frames=[i for i in hits if i>last])


def refine_shot(shot,folder,data,output,cancel):
    folder = Path(folder)
    manifest = read_json(folder/'people.json',{})
    tracks = {t['id']:t for t in manifest.get('tracks',[])}
    length = shot['end'] - shot['first']
    for actor in shot['actors']:
        cancel()
        origins = actor.get('source_person_ids',[])
        if len(origins)!=1 or origins[0] not in tracks or not actor.get('raw'):continue
        if actor.get('kind') not in ('BASE_1','BASE_2') or actor.get('raw_segments'):continue
        if any(actor.get(k) for k in ('support','schematic','complete_partial')):continue
        if actor.get('role_type')=='anthropomorphic':continue
        bounds = actor.get('presence',{}).get('visible_range')
        track = dict(tracks[origins[0]],fps=manifest['fps'])
        if (len(shot['actors'])==2 or track.get('edge_observations')) and len(track['runs'])==1:
            try:from . import previs_crop_continuity
            except ImportError:import previs_crop_continuity
            previs_crop_continuity.extend(actor,shot,folder,data,{**tracks,origins[0]:track},output,cancel)
            if actor.get('presence',{}).get('cropped_edges'):continue
        try:from . import previs_track_entry
        except ImportError:import previs_track_entry
        previs_track_entry.extend(actor,shot,folder,data,output,track,cancel)
        if actor.get('presence',{}).get('tracked_entry'):continue
        if bounds and length-bounds[1]<2:continue
        if any(k in actor.get('presence',{}) for k in ('tracked_exit','tracked_tail')):continue
        if any(a is not actor and a['id']==actor['id'] for a in shot['actors']):continue
        if len(track['runs'])==1:
            try:
                from . import previs_track_exit
            except ImportError:
                import previs_track_exit
            previs_track_exit.extend(actor,shot,folder,data,track,output,cancel)
            if actor.get('presence',{}).get('tracked_exit'):continue
        if bounds and length-bounds[1]>round(.72*data['fps']):continue
        _extend(actor,shot,folder,data,track,output,cancel)
