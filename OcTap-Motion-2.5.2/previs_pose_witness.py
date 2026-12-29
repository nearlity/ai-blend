"""Recover uncertain measured joints using the installed independent pose model."""
from pathlib import Path
from collections import deque
import numpy as np

try:
    from . import previs_source_joints as joints
    from . import previs_limb_texture as texture
    from .storage import read_json, file_hash
except ImportError:
    import previs_source_joints as joints
    import previs_limb_texture as texture
    from storage import read_json, file_hash


def corroborate(primary, secondary, boxes, frames, height, fps, *, flow=None):
    """Confirm uncertain points only near an observed box on adjacent exposures."""
    xy = primary[:,:,:2]
    alt = secondary[:,:,:2]
    span = np.linalg.norm(boxes[:,2:]-boxes[:,:2],axis=1)
    threshold = np.maximum(2.,np.minimum(.02*height,.037*span))[:,None]
    inside = ((alt >= boxes[:,None,:2]) & (alt <= boxes[:,None,2:])).all(axis=2)
    valid = inside & np.isfinite(secondary).all(2) & (secondary[:,:,2]>=.68)
    distance = np.linalg.norm(alt-xy,axis=2)
    agree = valid & (primary[:,:,2]>=.33) & (distance<=threshold)
    step = max(1,int(np.ceil(fps/30.)))
    adjacent = np.diff(frames)<=step
    neighbour = np.zeros_like(agree)
    neighbour[:-1] |= agree[1:] & adjacent[:,None]
    neighbour[1:] |= agree[:-1] & adjacent[:,None]
    accept = agree & neighbour & (primary[:,:,2]<.65)
    # A strong isolated detector spike can also be rejected when both neighbours
    # agree across models and only one model left the measured limb trajectory.
    spikes = np.zeros_like(accept)
    if len(frames)>=3 and flow is not None:
        anchor = agree[:-2] & agree[2:] & adjacent[:-1,None] & adjacent[1:,None]
        ratio = ((frames[1:-1]-frames[:-2])/(frames[2:]-frames[:-2]))[:,None,None]
        path = alt[:-2]*(1-ratio)+alt[2:]*ratio
        spikes[1:-1] = (flow[1:-1] & anchor & valid[1:-1] & (distance[1:-1]>3*threshold[1:-1])
                         & (np.linalg.norm(alt[1:-1]-path,axis=2)<.45*threshold[1:-1]))
    result = np.zeros_like(primary)
    measured = accept | spikes
    result[measured] = secondary[measured]
    result[:,:,:2][accept] = (.75*alt+.25*xy)[accept]
    return result


def _optical_support(gray, primary, secondary, frames, scale):
    import cv2
    mask = np.zeros(primary.shape[:2],bool)
    xy = np.asarray(secondary[:,:,:2]*scale,dtype=np.float32)
    conflict = ((primary[:,:,2]>=.65) & (secondary[:,:,2]>=.68)
                & (np.linalg.norm((primary[:,:,:2]-secondary[:,:,:2])*scale,axis=2)>3))
    for i in np.flatnonzero(conflict.any(1)):
        if i == 0 or i+1 >= len(frames) or any(gray[j] is None for j in (i-1,i,i+1)):
            continue
        js = np.flatnonzero(conflict[i])
        points = xy[i,js,None]
        ok = np.ones(len(js),bool)
        for j in (i-1,i+1):
            moved,seen,_ = cv2.calcOpticalFlowPyrLK(gray[i],gray[j],points,None,winSize=(15,15),maxLevel=2)
            if moved is None:
                ok[:] = False
                break
            back,visible,_ = cv2.calcOpticalFlowPyrLK(gray[j],gray[i],moved,None,winSize=(15,15),maxLevel=2)
            if back is None:
                ok[:] = False
                break
            ok &= (seen.ravel().astype(bool) & visible.ravel().astype(bool)
                   & (np.linalg.norm(back[:,0]-points[:,0],axis=1)<1.0)
                   & (np.linalg.norm(moved[:,0]-xy[j,js],axis=1)<2.5))
        mask[i,js] = ok
    return mask


def _needs_witness(frames, pose, rects, height, fps):
    """Request a second reading on weak stretches and isolated confident reversals."""
    bounded = np.isfinite(rects).all(1)
    adjacent = np.diff(frames) <= max(1, int(np.ceil(fps/30.)))
    weak = ((pose[:,5:,2] >= .33) & (pose[:,5:,2] < .65)).any(1) & bounded
    pairs = weak[:-1] & weak[1:] & adjacent
    seeds = np.r_[False,pairs] | np.r_[pairs,False]
    if len(frames) >= 3:
        # Both a real abrupt motion and a detector jump deserve inspection.
        # Only independent image evidence can change the first estimate.
        xy = pose[:,5:,:2]
        into = xy[1:-1] - xy[:-2]
        away = xy[2:] - xy[1:-1]
        strong = pose[:,5:,2] >= .65
        scale = np.linalg.norm(rects[1:-1,2:] - rects[1:-1,:2],axis=1)
        limit = np.maximum(.018*height,.035*scale)[:,None]
        reverse = ((into*away).sum(2) < 0) & (np.minimum(np.linalg.norm(into,axis=2),
            np.linalg.norm(away,axis=2)) > limit)
        isolated = reverse & strong[1:-1] & strong[:-2] & strong[2:]
        seeds[1:-1] |= isolated.any(1) & adjacent[:-1] & adjacent[1:]
        crossing = texture.possible_crossings(pose, height)
        seeds[1:-1] |= crossing[1:-1].any(1) & adjacent[:-1] & adjacent[1:]
    select = seeds.copy()
    select[:-1] |= seeds[1:] & adjacent
    select[1:] |= seeds[:-1] & adjacent
    for joint in (9,10,13,14,15,16):
        jump = np.linalg.norm(np.diff(pose[:,joint,:2],axis=0),axis=1) > max(4.,.025*height)
        jump &= (np.minimum(pose[:-1,joint,2],pose[1:,joint,2])>=.5) & adjacent
        select[:-1] |= jump
        select[1:] |= jump
    return select & bounded


def _candidates(shot, size, fps):
    folder = Path(shot['camera']).parent.parent
    manifest = read_json(folder/'people.json', {}) or {}
    summary = read_json(folder/'people-result.json', {}) or {}
    if summary.get('completion'):
        summary = read_json(folder/'people-original.json', {}) or {}
    if not manifest.get('fps') or manifest['fps'] != summary.get('fps'):
        return
    wh = np.array([manifest['width'],manifest['height']])
    tracks = {str(t['id']):t for t in manifest.get('tracks',[])}
    actors = {str(i) for a in shot.get('actors',[]) if not a.get('schematic')
              for i in a.get('source_person_ids',[])}
    for row in summary.get('results',[]):
        ident = str(row['person_id'])
        if (ident not in actors or not row.get('ok') or not row.get('skeleton') or row.get('completion')
                or ident not in tracks or tracks[ident].get('role_type')
                or row.get('metadata',{}).get('execution',{}).get('pose_source') in ('accepted_role_rect_rtmpose','vitpose_h_full_frame')):
            continue
        run = tracks[ident]['runs'][int(row['run'])]
        boxes = joints._run_boxes(run)
        if boxes is None:
            continue
        try:
            raw = joints._row_frames(row,run,boxes,fps,manifest['fps'],size,wh,shot['end']-shot['first'])
        except joints._ERRORS:
            continue
        if raw is None:
            continue
        frames,ticks,pose,_ = raw
        rects = boxes[ticks-run['first']]
        select = _needs_witness(frames,pose,rects,wh[1],fps)
        if select.any():
            yield row,frames[select],pose[select],rects[select],wh


def collect(data, output, cancel):
    """One lazy model per job. Sidecars belong to this generation's shot folder."""
    report = dict(state='not_needed',model='vitpose_h',checked_exposures=0,confirmed_points=0)
    if not any(shot.get('camera') and any(a.get('source_person_ids') and not a.get('schematic')
               for a in shot.get('actors', ())) for shot in data['shots']):
        return report
    import cv2
    import torch
    try:
        from .interaction_runtime import pose_model, POSE_SHA256
    except ImportError:
        from interaction_runtime import pose_model, POSE_SHA256
    path = pose_model()
    if path is None or not torch.cuda.is_available():
        return dict(state='unavailable',model='vitpose_h')
    from gvhmr.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from gvhmr.utils.preproc.vitfeat_extractor import get_batch
    from gvhmr.utils.preproc.vitpose import VitPoseExtractor

    size = np.array([data['width'],data['height']])
    model = None
    optical_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    optical_engine.setFinestScale(0)
    try:
        for index,shot in enumerate(data['shots']):
            if not shot.get('camera'):
                continue
            folder = Path(shot['camera']).parent.parent
            hand_guides = []
            for row,frames,primary,boxes,wh in _candidates(shot,size,data['fps']):
                cancel()
                if model is None:
                    if torch.cuda.mem_get_info()[0] < 4*1024**3:
                        return dict(report,state='insufficient_vram')
                    if file_hash(path)!=POSE_SHA256:
                        return dict(report,state='invalid_model')
                    model = VitPoseExtractor(ckpt_path=str(path),batch_size=1,tqdm_leave=False)
                report['state'] = 'checked'
                source = folder/'input.mp4'
                cap = cv2.VideoCapture(str(source))
                secondary = np.zeros_like(primary)
                surface_points = np.zeros_like(primary)
                velocities = np.full((*primary.shape[:2],2),np.nan,dtype=np.float32)
                recent = deque(maxlen=3)
                optical = np.zeros(primary.shape[:2],bool)
                try:
                    if not cap.isOpened():
                        continue
                    dims = np.array([cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)])
                    factor = dims/wh
                    if (min(dims)<2 or abs(factor[0]-factor[1])*min(wh)>2*max(factor)
                            or abs(cap.get(cv2.CAP_PROP_FPS)-data['fps'])>.01):
                        continue
                    mini = np.maximum(2,np.rint(dims*min(1.,480/dims[0])).astype(int))
                    cursor = -1
                    for i,f in enumerate(frames):
                        cancel()
                        if cursor is None or f-cursor>18:
                            if not cap.set(cv2.CAP_PROP_POS_FRAMES,int(f)):
                                recent.clear()
                                cursor = None
                                continue
                            cursor = int(f)-1
                        ok = True
                        while cursor < f:
                            ok = cap.grab()
                            cursor+=1
                            if not ok:
                                break
                        if ok:
                            ok,image = cap.retrieve()
                        if not ok:
                            recent.clear()
                            cursor = None
                            continue
                        recent.append(cv2.cvtColor(cv2.resize(image,tuple(mini),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY))
                        box = torch.as_tensor((boxes[i]*np.tile(factor,2))[None],dtype=torch.float32)
                        roi = get_bbx_xys_from_xyxy(box,base_enlarge=1.2)
                        imgs,info = get_batch(image[None,...,::-1].copy(),roi,img_ds=1,path_type='np')
                        p = model.extract(imgs,info,img_ds=1).cpu().numpy()[0]
                        secondary[i] = p
                        secondary[i,:,:2] /= factor
                        step = max(1,int(np.ceil(data['fps']/30.)))
                        if len(recent)>=2 and frames[i]-frames[i-1]<=step:
                            segment=slice(i-1,i+1)
                            velocities[i],surface_points[i] = texture.visible_motion(
                                (recent[-2],recent[-1]),primary[segment],secondary[segment],
                                mini/wh,engine=optical_engine)
                        if len(recent) == 3:
                            window = slice(i-2,i+1)
                            optical[i-1] = _optical_support(recent,primary[window],
                                secondary[window],frames[window],mini/wh)[1]
                            if max(np.diff(frames[window])) <= step:
                                rescued = texture.resolve_triplet(
                                    recent,primary[window],secondary[window],mini/wh)
                                use=rescued[:,2]>=.65
                                surface_points[i-1,use]=rescued[use]
                        report['checked_exposures'] += 1
                finally:
                    cap.release()
                points = corroborate(primary,secondary,boxes,frames,wh[1],data['fps'],flow=optical)
                surface = surface_points[:,:,2] >= .65
                if surface.any():
                    points[surface] = surface_points[surface]
                    report['surface_confirmed_points'] = report.get('surface_confirmed_points',0)+int(surface.sum())
                for i,f in enumerate(frames):
                    # Independent palm/wrist verification is useful where the
                    # two whole-body models disagree or report a weak wrist.
                    wrist = [9,10]
                    if not np.any((secondary[i,wrist,2]>=.55) & ((primary[i,wrist,2]<.65)
                            | (np.linalg.norm(secondary[i,wrist,:2]-primary[i,wrist,:2],axis=1)>.015*wh[1]))):
                        continue
                    a,b = primary[i].copy(),secondary[i].copy()
                    a[:,:2] *= factor
                    b[:,:2] *= factor
                    hand_guides.append(dict(frame=int(f),id=str(row['person_id']),run=int(row['run']),
                        box=(boxes[i]*np.tile(factor,2)).tolist(),rtm=a.tolist(),vit=b.tolist()))
                count = int((points[:,:,2]>0).sum())
                pairs = int(np.isfinite(velocities).all(2).sum())
                if not count and not pairs:
                    continue
                ident,run = str(row['person_id']),int(row['run'])
                # No user path fragment is used for the filename.
                entry = f'{ident}:{run}'
                witnesses = shot.setdefault('verified_pose',{})
                dest = Path(output)/f'shot-{index+1:02}'/f'pose-witness-{len(witnesses):04}.npz'
                dest.parent.mkdir(parents=True,exist_ok=True)
                stamp = np.asarray(joints._stamp(Path(row['skeleton']).parent/'cache/input/preprocess'/joints.CACHE_NAME))
                tmp = dest.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,frames=frames,points=points,size=wh,raw_stamp=stamp,
                                    velocities=velocities,detector_xy=primary[:,:,:2])
                tmp.replace(dest)
                witnesses[entry] = dict(path=str(dest),points=count,measured_surface_pairs=pairs,
                    body_result=str(Path(row['skeleton']).parent/'cache/input/hmr4d_results.pt'))
                report['confirmed_points'] += count
                report['measured_surface_pairs'] = report.get('measured_surface_pairs',0)+pairs
            if hand_guides:
                try:from . import previs_hand_observations
                except ImportError:import previs_hand_observations
                hands = previs_hand_observations.measure(folder/'input.mp4',hand_guides,Path(output)/f'shot-{index+1:02}'/'hands',cancel=cancel)
                if hands:
                    shot['verified_hands'] = hands
                    report['confirmed_wrists'] = report.get('confirmed_wrists',0)+len(hands)
    except torch.cuda.OutOfMemoryError:
        report['state'] = 'insufficient_vram'
    finally:
        if model is not None:
            del model
            torch.cuda.empty_cache()
    return report
