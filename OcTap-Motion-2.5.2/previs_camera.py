"""Background-only camera refinement from immutable depth/pose observations."""
import numpy as np

if __package__:
    from . import previs_background as background
else:
    import previs_background as background


PAN_TAIL_KEY='fixed_focal_pan_tail_v2'
PAN_TILT_KEY='verified_pan_tilt_tail_v1'
ROTATION_GAPS_KEY='verified_rotation_gaps_v1'


def retained_fit(path, previous, candidate, K, count):
    """An unsupported recheck must not flatten a previously solved shot."""
    from zipfile import BadZipFile
    evidence = candidate['background_evidence']
    old = previous.get('background_evidence') or {}
    if (previous.get('algorithm') != 'registered-depth-lens-v6' or not path.is_file()
            or len(previous.get('frames', ())) != count
            or (old.get('source') and old['source'] != evidence.get('source'))
            or candidate.get('supported_frames', 0) >= 2 or candidate.get('bearing_frames')
            or 'focal_px' in candidate
            or not (previous.get('supported_frames', 0) >= 2 or previous.get('bearing_frames')
                    or 'focal_px' in previous)):
        return None
    try:
        with np.load(path, allow_pickle=False) as saved:
            lens, pose = saved['K'], saved['E']
    except (OSError, KeyError, ValueError, EOFError, BadZipFile):
        return None
    if (lens.shape != (3,3) or pose.shape != (count,4,4) or not np.isfinite(pose).all()
            or not np.isfinite(lens).all() or not np.allclose(lens[:2,2], K[:2,2])):
        return None
    review = dict(evidence, retained_previous=True, recheck_supported_frames=candidate['supported_frames'])
    return lens, pose, dict(previous, background_evidence=review)


def depth_support(z,confidence,depth,depth_confidence):
    valid=np.asarray(depth)[np.isfinite(depth)&(np.asarray(depth)>0)]
    conf=np.asarray(depth_confidence)[np.isfinite(depth_confidence)]
    if not len(valid) or not len(conf):return np.zeros(np.asarray(z).shape,dtype=bool)
    return np.isfinite(z)&(z>0)&(z<=np.quantile(valid,.98))&np.isfinite(confidence)&(confidence>0)&(confidence>=np.quantile(conf,.1))


def pan_tail_start(report, count, fps):
    """Only consider a long unsupported tail after an initially solved camera."""
    frames=report.get('frames', [])
    if len(frames)!=count or report.get('focal_px') is not None:
        return None
    hits=np.flatnonzero([q.get('inliers',0)>=15 for q in frames])
    if len(hits)<max(8, .5*fps) or hits[0]>.25*fps or count-1-hits[-1]<1.5*fps:
        return None
    return int(hits[-1])


def tail_angles(steps, start, fps, model_votes=None):
    """Integrate supported horizontal bearings; hold the camera through gaps."""
    from scipy.ndimage import gaussian_filter1d
    angles=np.asarray(steps[start+1:],dtype=float).copy()
    hits=np.flatnonzero(np.isfinite(angles))
    if len(hits)<fps:
        return None
    # Fill only short dropouts bounded by motion in the same direction.
    for left,right in zip(hits,hits[1:]):
        if 1<right-left<=max(2,round(.13*fps)) and angles[left]*angles[right]>0:
            angles[left+1:right]=np.linspace(angles[left],angles[right],right-left+1)[1:-1]
    present=np.isfinite(angles)
    spans=np.flatnonzero(np.diff(np.r_[False,present,False].astype(int))).reshape(-1,2)
    if model_votes is not None:
        votes=np.asarray(model_votes[start+1:])
        # Work within each continuous span. Nearby well-observed rotation can
        # support ambiguous low-motion frames but cannot cross a tracking gap.
        for first,end in spans:
            window=min(2*round(.4*fps)+1,end-first)
            kernel=np.ones(window,dtype=int)
            section=votes[first:end]
            wins=np.convolve(section==1,kernel,'same')
            losses=np.convolve(section==-1,kernel,'same')
            present[first:end]&=(wins>=max(2,round(.12*fps)))&(wins>losses)
        spans=np.flatnonzero(np.diff(np.r_[False,present,False].astype(int))).reshape(-1,2)
    increments=np.zeros_like(angles)
    for first,end in spans:
        values=angles[first:end]
        travel=float(abs(values.sum()))
        if (end-first>=.5*fps and travel>=np.deg2rad(4) and
                travel>=.85*np.abs(values).sum() and np.max(abs(values))*fps<np.deg2rad(110)):
            increments[first:end]=gaussian_filter1d(values,.7,mode='nearest')
    sweep=np.r_[0.,increments.cumsum()]
    # Mixed/parallax-heavy fragments do not justify extending a shot's pose.
    if not np.deg2rad(15)<=np.ptp(sweep)<=np.deg2rad(155):
        return None
    return sweep


def _verified_pan_tilt(video,people,K,count,start,fps,cancel):
    """Restore a tilted pan when independent depth-camera and background bearings agree."""
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    try:from . import previs_background
    except ImportError:import previs_background
    if video is None:return []
    raw=Path(video).parent/'da3-raw.npz'
    if not raw.is_file():return []
    with np.load(raw,allow_pickle=False) as depth:
        if not {'indices','extrinsics'} <= set(depth.files):return []
        sample=depth['indices'].astype(int)
        slots=np.flatnonzero((sample>=start)&(sample<count))
        if len(slots)<2:return []
        first,last=slots[0],slots[-1]
        a,b=sample[first],sample[last]
        if b-a < .55*(count-1-start):return []
        observed=depth['extrinsics'][:,:3,:3]
        turn=observed[last] @ observed[first].T
        amount=Rotation.from_matrix(turn).as_rotvec()
        if abs(amount[0])<np.deg2rad(3) or abs(amount[1])<np.deg2rad(12):return []
    R,quality=previs_background.track(video,people,K,count,fps,cancel,start=start)
    good=np.array([q.get('inliers',0)>=35 and q.get('error_px',np.inf)<2.5 for q in quality[1:]])
    if not len(good) or np.mean(good)<.95:return []
    # Compare actual rotations in the common overlap. A translating camera
    # or a zoom that merely moves image pixels must not invent a world turn.
    delta=R[b-start] @ R[a-start].T
    error=Rotation.from_matrix(delta @ turn.T).magnitude()
    if error > min(np.deg2rad(3),.14*np.linalg.norm(amount)):return []
    return Rotation.from_matrix(R @ R[0].T).as_quat().tolist()


def _closed_rotation_gaps(video, people, K, E, report, fps, cancel):
    """Recover measured camera motion between two independently solved stretches."""
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    try:from . import previs_background
    except ImportError:import previs_background
    frames=report.get('frames',[])
    if video is None or len(frames)!=len(E) or not report.get('rotation_only') or 'focal_px' in report:
        return []
    reliable=np.array([q.get('inliers',0)>=15 for q in frames])
    gaps=np.flatnonzero(np.diff(np.r_[False,~reliable,False].astype(int))).reshape(-1,2)
    margin=max(5,round(.5*fps))
    spans=[(a-margin,b+margin) for a,b in gaps if b-a>=1.25*fps and a>=margin and b+margin<len(E)
           and reliable[a-margin:a].mean()>=.75 and reliable[b:b+margin].mean()>=.75]
    raw=Path(video).parent/'da3-raw.npz'
    if not spans or not raw.is_file():return []
    with np.load(raw,allow_pickle=False) as depth:
        if not {'indices','extrinsics'}<=set(depth.files):return []
        samples=depth['indices'].astype(int)
        observed=depth['extrinsics'][:,:3,:3]
    def angle(a,b):
        return Rotation.from_matrix(a@b.transpose(0,2,1)).magnitude()
    curves=[]
    for first,last in spans:
        inside=np.flatnonzero((samples>=first+margin)&(samples<last-margin))
        reference=np.flatnonzero((samples>=0)&(samples<first)&reliable[samples.clip(0,len(E)-1)])
        if not len(reference) or not len(inside):continue
        ref=reference[-1]
        pose=observed[inside]@observed[ref].T@E[samples[ref],:3,:3]
        before=angle(E[samples[inside],:3,:3],pose)
        if np.max(before)<np.deg2rad(6):continue
        R,quality=previs_background.track(video,people,K,last+1,fps,cancel,start=first)
        good=[q.get('inliers',0)>=35 and q.get('error_px',np.inf)<2.5 for q in quality[1:]]
        if np.mean(good)<.96 or any(not any(good[i:i+3]) for i in range(len(good)-2)):continue
        curve=R @ R[0].T @ E[first,:3,:3]
        closure=Rotation.from_matrix(E[last,:3,:3]@curve[-1].T).as_rotvec()
        if np.linalg.norm(closure)>np.deg2rad(2.5):continue
        t=np.linspace(0,1,len(curve));ease=t*t*(3-2*t)
        curve=Rotation.from_rotvec(ease[:,None]*closure).as_matrix()@curve
        after=angle(curve[samples[inside]-first],pose)
        if np.max(after)>np.deg2rad(4) or np.max(after)>.55*np.max(before):continue
        # Ease the join inside the two well-observed shoulders, never across a cut.
        u=np.clip(np.minimum(np.arange(len(t)),np.arange(len(t))[::-1])/margin,0,1)
        weight=u*u*(3-2*u);original=E[first:last+1,:3,:3]
        change=Rotation.from_matrix(curve@original.transpose(0,2,1)).as_rotvec()
        curve=Rotation.from_rotvec(weight[:,None]*change).as_matrix()@original
        curves.append({'first':int(first),'rotations':Rotation.from_matrix(curve).as_quat().tolist()})
    return curves


def extend_pan(video, people, K, E, report, fps, cancel):
    from scipy.spatial.transform import Rotation
    try:from .previs_lens import track
    except ImportError:from previs_lens import track
    if report.get('focal_px') is not None:
        try:from .previs_zoom_calibration import recheck
        except ImportError:from previs_zoom_calibration import recheck
        E = recheck(video,people,K,E,report,fps,cancel)
    if ROTATION_GAPS_KEY not in report:
        report[ROTATION_GAPS_KEY]=_closed_rotation_gaps(video,people,K,E,report,fps,cancel)
    if report[ROTATION_GAPS_KEY]:
        E=E.copy()
        for item in report[ROTATION_GAPS_KEY]:
            start=item['first'];curve=Rotation.from_quat(item['rotations']).as_matrix()
            part=E[start:start+len(curve),:3,:]
            change=curve@part[:,:3,:3].transpose(0,2,1)
            part[:]=change@part
    start=pan_tail_start(report,len(E),fps)
    if start is None:
        try:from .previs_camera_anchor_guard import recover
        except ImportError:from previs_camera_anchor_guard import recover
        return recover(video,people,K,E,report,fps,cancel)
    # This is derived from the original fixed-anchor estimate; keep that NPZ
    # intact so older jobs and alternative takes retain their camera.
    if PAN_TAIL_KEY not in report:
        steps=[None]*len(E)
        votes=np.zeros(len(E),np.int8)
        track(video,people,K,len(E),fps,cancel,pan_steps=steps,pan_votes=votes,pan_only=True)
        sweep=tail_angles(steps,start,fps,votes)
        report[PAN_TAIL_KEY]=sweep.tolist() if sweep is not None else []
    sweep=report[PAN_TAIL_KEY]
    if len(sweep)!=len(E)-start:
        if not report.get('rotation_only'):return E
        if PAN_TILT_KEY not in report:
            report[PAN_TILT_KEY]=_verified_pan_tilt(video,people,K,len(E),start,fps,cancel)
        measured=report[PAN_TILT_KEY]
        if len(measured)!=len(E)-start:return E
        turn=Rotation.from_quat(measured).as_matrix()
    else:
        turn=Rotation.from_euler('y',np.asarray(sweep)[:,None]).as_matrix()
    output=E.copy()
    # Left multiplication in camera coordinates rotates both R and t; the
    # camera centre and focal length are identical to the original estimate.
    output[start:,:3,:]=turn@E[start:,:3,:]
    return output


def estimate(video_path,depth_data,people,frame_count,fps,cancel=lambda:None,*,diagnostic_folder=None):
    import cv2
    from scipy.spatial.transform import Rotation
    from scipy.ndimage import gaussian_filter1d
    try:from .previs_geometry import sample_rotations,sample_vectors,project
    except ImportError:from previs_geometry import sample_rotations,sample_vectors,project
    if __package__:
        from .diagnostic_performance import Timeline
    else:
        from diagnostic_performance import Timeline
    perf = Timeline(diagnostic_folder) if diagnostic_folder else None
    d=depth_data;h,w=map(int,d['original_hw']);ph,pw=map(int,d['processed_hw'])
    anchor_times=d['indices']/fps;times=np.arange(frame_count)/fps
    raw=np.tile(np.eye(4),(len(anchor_times),1,1));raw[:,:3]=d['extrinsics']
    raw=raw@np.linalg.inv(raw[0])
    K=np.median(d['intrinsics'],axis=0);K[0]*=w/pw;K[1]*=h/ph
    # One focal length per shot; unconstrained model noise is not a zoom.
    K[0,2]=w/2;K[1,2]=h/2
    K[1,1]=K[0,0]  # Source video has square pixels; no per-shot render aspect change.
    if not .25*w<K[0,0]<5*w:raise ValueError('镜头焦距估计超出范围')
    E=np.tile(np.eye(4),(frame_count,1,1));E[:,:3,:3]=sample_rotations(anchor_times,raw[:,:3,:3],times);E[:,:3,3]=sample_vectors(anchor_times,raw[:,:3,3],times)
    sw=768;sh=round(h*sw/w);small_K=K.copy();small_K[:2]*=sw/w
    people = background.camera_input(video_path, people, frame_count, fps)
    def mask(frame):
        return background.background_mask(people,frame,fps,sw,sh,source=(w,h),pad=12,margin=.12)
    cap=cv2.VideoCapture(str(video_path));sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.025);matcher=cv2.BFMatcher()
    anchors=[]
    for j,index in enumerate(d['indices']):
        cancel()
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=int(index):cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
        ok,im=cap.read()
        if not ok:continue
        im=cv2.resize(im,(sw,sh));keys,des=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask(int(index)))
        if des is None:continue
        xy=np.array([k.pt for k in keys]);uv=xy*np.array([pw/sw,ph/sh]);ix=np.clip(uv[:,0].astype(int),0,pw-1);iy=np.clip(uv[:,1].astype(int),0,ph-1)
        z=d['depth'][j,iy,ix];conf=d['depth_conf'][j,iy,ix]
        # Quantized/saturated confidence can be constant (often exactly 1).
        # A strict comparison discarded every point in otherwise valid anchors.
        keep=depth_support(z,conf,d['depth'][j],d['depth_conf'][j])
        points=np.c_[xy,np.ones(len(xy))]@np.linalg.inv(small_K).T*z[:,None]
        points=(points-raw[j,:3,3])@raw[j,:3,:3]
        anchors.append((int(index),xy[keep],des[keep],points[keep]))
    try:from .previs_camera_anchors import connected
    except ImportError:from previs_camera_anchors import connected
    anchors, anchor_registration = connected(anchors, size=(sw,sh))
    if perf:perf.lap("背景锚点特征和配准")
    # Single-frame clips can report a successful rewind while remaining at EOF.
    if frame_count==1:
        cap.release();cap=cv2.VideoCapture(str(video_path))
    else:cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    quality=[];bearing_rotations=[]
    for i in range(frame_count):
        cancel();ok,im=cap.read()
        if not ok:cap.release();raise ValueError('相机帧解码不完整')
        keys,des=sift.detectAndCompute(cv2.cvtColor(cv2.resize(im,(sw,sh)),cv2.COLOR_BGR2GRAY),mask(i))
        best=None
        if des is not None:
            # Later views must first be registered into the initial anchor's
            # metric gauge. Their raw independent depth scales are never mixed.
            candidates = sorted(anchors,key=lambda a:abs(a[0]-i))[:3]
            for ai,axy,ades,xyz in candidates:
                if len(ades)<12:continue
                matches=[pair[0] for pair in matcher.knnMatch(ades,des,k=2) if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
                if len(matches)<18:continue
                pts=np.float64([xyz[m.queryIdx] for m in matches]);obs=np.float64([keys[m.trainIdx].pt for m in matches])
                selected = background.distributed_support(axy[[m.queryIdx for m in matches]],obs,(sw,sh))
                if selected is not None:
                    pts,obs = pts[selected],obs[selected]
                rv=cv2.Rodrigues(E[i,:3,:3])[0];tv=E[i,:3,3].copy()
                ok,rvec,tvec,inliers=cv2.solvePnPRansac(pts,obs,small_K,None,rv,tv,useExtrinsicGuess=True,iterationsCount=150,reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok or inliers is None or len(inliers)<15:continue
                inliers=inliers.ravel();pred=cv2.projectPoints(pts,rvec,tvec,small_K,None)[0][:,0];err=np.linalg.norm(pred-obs,axis=-1)
                coverage=np.ptp(obs[inliers],axis=0)/[sw,sh]
                if min(coverage)<.18:continue
                score=len(inliers)/max(1,float(np.median(err[inliers])))
                # Compare to rotation-only bearings. Low parallax does not
                # justify camera translation, even if PnP can fit one.
                source=pts[inliers];source=source/np.linalg.norm(source,axis=1,keepdims=True)
                target=np.c_[obs[inliers],np.ones(len(inliers))]@np.linalg.inv(small_K).T;target/=np.linalg.norm(target,axis=1,keepdims=True)
                u,_,vt=np.linalg.svd(target.T@source);rotation=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
                rotation_error=float(np.median(np.linalg.norm(project(pts[inliers]@rotation.T,small_K)-obs[inliers],axis=1)))
                if best is None or score>best[0]:best=(score,cv2.Rodrigues(rvec)[0],tvec.ravel(),dict(matches=len(matches),excluded_local_matches=len(matches)-len(pts),inliers=len(inliers),error_px=float(np.median(err[inliers])*w/sw),rotation_error_px=rotation_error*w/sw,coverage=coverage.tolist(),anchor=ai),rotation)
        if best is not None:E[i,:3,:3]=best[1];E[i,:3,3]=best[2];quality.append(best[3]);bearing_rotations.append(best[4])
        else:quality.append(dict(matches=0,inliers=0,error_px=None,estimated=True));bearing_rotations.append(np.eye(3))
    cap.release()
    if perf:perf.lap("逐帧背景特征和 PnP")
    accepted=np.array([q.get('inliers',0)>=15 for q in quality])
    valid=np.flatnonzero(accepted)
    low_parallax=bool(len(valid) and np.median([quality[i]['rotation_error_px'] for i in valid])<3.5)
    if low_parallax:
        E[:,:3,:3]=np.array(bearing_rotations);E[:,:3,3]=0
    if len(valid)>=2:
        E[:,:3,:3]=sample_rotations(valid/fps,E[valid,:3,:3],times)
        E[:,:3,3]=sample_vectors(valid/fps,E[valid,:3,3],times)
    else:
        # With no sustained background evidence, a fixed camera is a safer
        # previs approximation than an invented forward move.
        E[:]=np.eye(4)
    # Very brief inserts cannot establish translational parallax reliably.
    # Keep observed orientation, and represent screen motion with actors.
    if frame_count/fps<1.:E[:,:3,3]=0
    # Smooth fitted camera, never across a cut. Intrinsics remain shot-local.
    if frame_count>5:
        q=Rotation.from_matrix(E[:,:3,:3]).as_quat()
        for i in range(1,len(q)):
            if q[i]@q[i-1]<0:q[i]*=-1
        q=gaussian_filter1d(q,max(1.,fps*.18),axis=0);q/=np.linalg.norm(q,axis=1,keepdims=True)
        from scipy.ndimage import median_filter
        E[:,:3,:3]=Rotation.from_quat(q).as_matrix();E[:,:3,3]=gaussian_filter1d(median_filter(E[:,:3,3],size=(5,1),mode='nearest'),max(1.,fps*.18),axis=0)
    # Re-anchor without changing any projections.
    E=E@np.linalg.inv(E[0])
    report=dict(frames=quality,coordinate_system='opencv world-to-camera',metric_scale_known=False,background_mask='expanded person boxes and same-shot detections',intrinsics_policy='constant per shot',motion_policy='single depth anchor; unsupported translation held',supported_frames=int(accepted.sum()),rotation_only=low_parallax)
    report['registered_depth_anchors'] = anchor_registration
    report['background_evidence'] = dict(people['_camera_evidence'],
        filtered_frames=sum(row.get('excluded_local_matches',0) > 0 for row in quality))
    if perf:perf.lap('相机插值和平滑')
    # A long moving view often leaves its first depth anchor. Keep measured
    # background bearings instead of freezing the entire remaining camera.
    # This is explicitly rotation-only: translation remains unresolved.
    if frame_count > 7*fps and accepted.mean() < .35:
        try:from .previs_background import track as track_bearings
        except ImportError:from previs_background import track as track_bearings
        bearings,bearing_quality=track_bearings(video_path,people or {},K,frame_count,fps,cancel)
        measured=np.array([q.get('inliers',0)>=25 and q.get('error_px',99)<2.5 for q in bearing_quality])
        if measured.mean()>=.65:
            E[:,:3,:3]=bearings;E[:,:3,3]=0
            report.update(rotation_only=True,motion_policy='continuous measured bearings; translation unresolved',
                          bearing_frames=int(measured.sum()),bearing_quality=bearing_quality)
    if frame_count/fps>=1.5:
        try:from .previs_lens import track
        except ImportError:from previs_lens import track
        start=pan_tail_start(report,frame_count,fps)
        steps=[None]*frame_count if start is not None else None
        votes=np.zeros(frame_count,np.int8) if steps is not None else None
        rotation,focal,observations=track(video_path,people or {},K,frame_count,fps,cancel,pan_steps=steps,pan_votes=votes)
        supported=sum(bool(q) for q in observations)/max(1,frame_count-1)
        zoom=float(np.percentile(focal,95)/np.percentile(focal,5))
        # Small depth/parallax noise must not animate every camera's lens.
        if supported>.8 and zoom>1.25:
            E[:,:3,:3]=rotation;E[:,:3,3]=0
            report.update(focal_px=focal.tolist(),lens_observations=observations,rotation_only=True,
                          intrinsics_policy='continuous background pan and zoom',motion_policy='background pan/zoom; translation unresolved')
        elif steps is not None:
            sweep=tail_angles(steps,start,fps,votes)
            report[PAN_TAIL_KEY]=sweep.tolist() if sweep is not None else []
    if perf:perf.lap("背景方位和焦距复查")
    return K,E,report
