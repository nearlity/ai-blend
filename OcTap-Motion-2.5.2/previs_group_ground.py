"""Joint camera gravity and support-plane calibration for a stationary standing group."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    from . import motion_smplx,previs_geometry as geo,previs_stance_support,previs_support
except ImportError:
    import motion_smplx,previs_geometry as geo,previs_stance_support,previs_support


def _unit(v):
    return v/max(np.linalg.norm(v),1e-9)


def fit_plane(eyes,rays,sole_offsets,depths,gravity):
    """The unknown depths are constrained by two independent depth cues, never by image Y alone."""
    initial=eyes+rays*depths[:,None]+sole_offsets
    def normal(v):
        return _unit(gravity+np.r_[v[:2],0.])
    def residual(v):
        feet=eyes+rays*(depths*np.exp(v[3:]))[:,None]+sole_offsets
        return np.r_[(feet@normal(v)-v[2])/.030,v[:2]/.13,v[3:]/.12]
    guess=np.r_[0.,0.,np.median(initial@gravity),np.zeros(len(eyes))]
    result=least_squares(residual,guess,bounds=(np.r_[-.31,-.24,-np.inf,[-.25]*len(eyes)],
                                               np.r_[.31,.24,np.inf,[.25]*len(eyes)]),loss='soft_l1')
    up=normal(result.x)
    return up,float(result.x[2]),depths*np.exp(result.x[3:])


def _actor(row,cams,ks,bodies,raw_depth,depth_indices,scale,size,fps):
    if row.get('raw_segments') or row.get('support') or not row.get('raw_path'):
        return
    ix=row['indices']
    if len(ix)<3 or len(ix)<.90*len(cams):return
    raw=motion_smplx.read_cache(row['raw_path'])
    frames=np.rint(ix/fps*30).astype(int)-row.get('source_first',0)
    if min(frames)<0 or max(frames)>=len(raw['kp2d']):return
    obs=raw['kp2d'][frames]
    torso=obs[:,[5,6,11,12]]
    shoulder,hip=torso[:,:2,:2].mean(1),torso[:,2:,:2].mean(1)
    length=np.linalg.norm(shoulder-hip,axis=1)
    good=((torso[:,:,2].min(1)>.4)&(shoulder[:,1]<hip[:,1]-.7*length)
          &(length>.09*size[1])&(hip[:,1]<size[1]*1.03))
    if good.mean()<.75:return
    # A walking, jumping or seated figure provides no stationary floor constraint.
    # A rail, stair or a second floor with visible feet takes precedence over a guessed plane.
    foot_seen=(obs[:,15:17,2]>.55)&(obs[:,15:17,1]<.97*size[1])
    if foot_seen.any(1).mean()>.28:return
    xy=(shoulder+hip)*.5
    if np.linalg.norm(np.ptp(np.percentile(xy[good],[10,90],axis=0),axis=0))>.19*np.median(length):return
    rest=(bodies['joints'][row['kind']]@geo.MODEL_TO_BODY)*row.get('height_scale',1.)
    p=previs_support.joint_positions(row['world_rotations'],row['root_positions'],rest)
    inc=raw['smpl_params_incam']
    ups=_world_up(raw,frames,cams[ix,:3,:3])
    up=_unit(np.median(ups[good],axis=0))
    if up[2]<.70 or np.percentile(ups[good]@up,15)<.98:return
    thigh=p[:,[1,2]]-p[:,[4,5]]
    if np.median((thigh@up)/np.linalg.norm(thigh,axis=2).clip(.01))<.76:return
    points=p[:,[16,17,1,2]].mean(1)
    feet=p[:,[7,8,10,11]]
    lowest=feet[np.arange(len(ix)),np.argmin(feet@up,axis=1)]-.035*up
    lens=ks[ix]
    uv=(xy-lens[:,:2,2])/lens[:,[0,1],[0,1]]
    rays=np.einsum('tij,tj->ti',cams[ix,:3,:3],np.c_[uv[:,0],-uv[:,1],-np.ones(len(ix))])
    metric=[]
    depth_at={int(t):j for j,t in enumerate(ix)}
    for j in np.unique(np.linspace(0,len(depth_indices)-1,min(9,len(depth_indices))).astype(int)):
        t=depth_at.get(int(depth_indices[j]))
        if t is None or not good[t]:continue
        z=raw_depth[j];h,w=z.shape
        x,y=np.rint(xy[t]*[w/size[0],h/size[1]]).astype(int)
        if not (2<=x<w-2 and 2<=y<h-2):continue
        patch=z[y-2:y+3,x-2:x+3]
        vals=patch[np.isfinite(patch)&(patch>0)]
        if len(vals)>12:metric.append(float(np.median(vals))*scale)
    if not metric:return
    center_depth=-np.einsum('ti,ti->t',points-cams[ix,:3,3],cams[ix,:3,2])
    body_depth=inc['transl'][frames,2]*lens[:,0,0]/raw['K_fullimg'][frames,0,0]
    if min(np.median(center_depth),np.median(body_depth),np.median(metric))<.15:return
    return dict(points=points,delta=lowest-points,eyes=cams[ix,:3,3],rays=rays,gravity=up,
                metric=np.median(metric),size_depth=np.median(body_depth),depth=center_depth)


def solve(world,cams,ks,bodies,depth,scale,size,fps):
    if not 2<=len(world)<=8 or len({r['person_id'] for r in world})!=len(world):return cams,None
    if any(len(r['indices'])<.9*len(cams) for r in world):return cams,None
    if max(np.linalg.norm(np.ptp(cams[:,:3,3],axis=0)),np.ptp(cams[:,2,2]))>.24:return cams,None
    samples=depth['depth']
    rows=[_actor(r,cams,ks,bodies,samples,depth['indices'],scale,size,fps) for r in world]
    if any(r is None for r in rows):return cams,None
    gravity=_unit(np.median([r['gravity'] for r in rows],axis=0))
    if min(r['gravity']@gravity for r in rows)<.985:return cams,None
    metric=np.array([r['metric'] for r in rows]);body=np.array([r['size_depth'] for r in rows])
    metric/=np.median(metric);body/=np.median(body)
    if max(abs(np.log(metric/body)))>.30:return cams,None
    median_depth=np.median([np.median(r['depth']) for r in rows])
    priors=median_depth*np.sqrt(metric*body)
    mid=lambda key:np.array([np.median(r[key],axis=0) for r in rows])
    up,plane,distances=fit_plane(mid('eyes'),mid('rays'),mid('delta'),priors,gravity)
    # If both independent measurements separate a front/back pair, a common
    # floor must not flatten them or reverse their order.
    for i in range(len(rows)):
        for j in range(i):
            if min(abs(metric[i]-metric[j]),abs(body[i]-body[j]))>.16 and (metric[i]-metric[j])*(body[i]-body[j])>0:
                if (distances[i]-distances[j])*(metric[i]-metric[j])<=0:return cams,None
    adjustments=[]
    for r,d in zip(rows,distances):
        target=r['eyes']+r['rays']*(r['depth']-np.median(r['depth'])+d)[:,None]
        error=(target+r['delta'])@up-plane
        if np.percentile(abs(error),90)>.115:return cams,None
        adjustments.append(target-r['points']-np.median(error)*up)
    rotation=Rotation.align_vectors([[0.,0.,1.]],[up])[0].as_matrix()
    shifted=cams.copy()
    shifted[:,:3,:3]=rotation@cams[:,:3,:3]
    shifted[:,:3,3]=cams[:,:3,3]@rotation.T
    for r,delta in zip(world,adjustments):
        r['root_positions']=(r['root_positions']+delta)@rotation.T
        r['world_rotations']=rotation@r['world_rotations']
    return shifted,dict(mode='standing group, common camera gravity and inferred support',
                        ground_z=plane,gravity=up.tolist(),actor_ids=[r['person_id'] for r in world],
                        depth_prior_m=priors.tolist(),depth_m=distances.tolist(),feet_observed=False)


try:from .previs_exterior import is_open_ground
except ImportError:from previs_exterior import is_open_ground


def _world_up(raw,local,camera_rotations):
    camera = Rotation.from_rotvec(raw['smpl_params_incam']['global_orient'][local]).as_matrix()
    gravity = Rotation.from_rotvec(raw['smpl_params_global']['global_orient'][local]).as_matrix()
    up_cv = (camera @ gravity.transpose(0,2,1))[:,:,1]
    vectors = np.einsum('tij,tj->ti',camera_rotations,up_cv*[1.,-1.,-1.])
    return vectors/np.linalg.norm(vectors,axis=1)[:,None].clip(1.e-8)


def _standing(raw,rest,rate):
    """Find planted and extended feet in the model's independent Y-up gauge."""
    _,joints = motion_smplx.compose_body(raw['smpl_params_global'],rest)
    if len(joints)<2:
        return np.zeros(len(joints),bool)
    thigh = joints[:,[4,5]]-joints[:,[1,2]]
    shin = joints[:,[7,8]]-joints[:,[4,5]]
    length = np.linalg.norm(thigh,axis=2)*np.linalg.norm(shin,axis=2)
    angle = ((thigh*shin).sum(2)/np.maximum(length,1.e-8)).clip(-1.,1.)
    extended = ((angle>=np.cos(np.deg2rad(25.)))&(length>1.e-6)).all(1)
    feet = joints[:,[[7,10],[8,11]]]
    stature = np.linalg.norm(rest[15]-rest[0])+np.mean(
        np.linalg.norm(rest[[1,2]]-rest[[4,5]],axis=1)+np.linalg.norm(rest[[4,5]]-rest[[7,8]],axis=1))
    action = np.linalg.norm(np.gradient(feet,1./rate,axis=0),axis=-1)
    quiet = (action<.18*stature)&(raw['static_probability'].reshape(len(feet),2,2)>.85)
    if quiet.sum()<6:
        return np.zeros(len(joints),bool)
    lowest = np.percentile(feet[...,1][quiet],15)
    return extended&(quiet&(feet[...,1]<lowest+.035*stature)).any(2).all(1)


def _native_samples(exposure_map,active,first,count,fps,rate):
    detector = np.arange(max(0,first), min(first+count,len(exposure_map)))
    native = exposure_map[detector]
    eligible = np.isin(native,active)&(native>=0)
    native,detector = native[eligible],detector[eligible]
    distance = np.abs(native/fps-detector/rate)
    order = np.lexsort((distance,native))
    native,detector = native[order],detector[order]
    keep = np.r_[True,np.diff(native)!=0][:len(native)]
    return native[keep],detector[keep]


def _spans(native,mask,minimum=1):
    indices = np.flatnonzero(mask)
    selected = native[indices]
    result = []
    if len(selected):
        cuts = np.split(indices,np.flatnonzero(np.diff(selected)!=1)+1)
        result = [rows for rows in cuts if len(rows)>=minimum]
    return result


def _ranges(native,runs):
    return [[int(native[part[0]]),int(native[part[-1]])+1] for part in runs]


def _track_evidence(manifest):
    try:
        from . import people_contact_groups
    except ImportError:
        import people_contact_groups
    count = manifest['frames']
    tracks = {str(track['id']):people_contact_groups._track_arrays(track,count)
              for track in manifest.get('tracks',())}
    separated = {}
    for who,(own,observed) in tracks.items():
        clear = observed.copy()
        for other,(boxes,seen) in tracks.items():
            if who!=other:
                clear &= ~(seen & (people_contact_groups._overlap(own,boxes)>.20))
        separated[who] = clear
    return separated


def _raw_sources(actor,summary):
    from pathlib import Path
    paths = [Path(row['path']) for row in actor.get('raw_segments',()) if row.get('path')]
    if not paths and actor.get('raw_path'):
        paths.append(Path(actor['raw_path']))
    hits = {}
    for row in summary.get('results',()):
        if row.get('skeleton') and not row.get('completion'):
            path = Path(row['skeleton']).parent/'cache/input/hmr4d_results.pt'
            hits.setdefault(path,[]).append(row)
    for path in dict.fromkeys(paths):
        rows = hits.get(path,())
        if len(rows)==1:
            yield path,rows[0]
        elif not rows and not actor.get('raw_segments') and 'source_first' in actor:
            yield path,dict(person_id=actor['person_id'],first=actor['source_first'])


def _measure_ground_run(actor,raw,path,run,exposure_map,separated,cameras,fps,rate,size,scale,model_path,video,cancel):
    first = int(run['first'])
    native,detector = _native_samples(exposure_map,actor['indices'],first,len(raw['kp2d']),fps,rate)
    who = str(run['person_id'])
    report = dict(source_track=who,cache=str(path),paired_native_exposures=len(native))
    if not len(native) or who not in separated:
        return np.empty((0,3)),dict(report,state='unmeasured_identity_or_clock')
    local = detector-first
    ankles = raw['kp2d'][local][:,[15,16]].copy()
    ankles[...,:2] *= scale
    visible = ((ankles[...,2]>.65)&(ankles[...,0]>.02*size[0])&(ankles[...,0]<.98*size[0])
               &(ankles[...,1]>.02*size[1])&(ankles[...,1]<.97*size[1])).all(1)
    isolated = visible & separated[who][detector]
    minimum = max(1,int(np.ceil(.50*fps)))
    report['visible_separated_ranges'] = _ranges(native,_spans(native,isolated))
    if not _spans(native,isolated,minimum):
        return np.empty((0,3)),dict(report,state='insufficient_visible_separate_feet')
    rest,_ = motion_smplx.model_reference(model_path,raw['smpl_params_global']['betas'])
    planted = isolated & _standing(raw,rest,rate)[local]
    proposed = _spans(native,planted,minimum)
    confirmed = [part for part in proposed
                 if previs_stance_support._planted_motion(video,native[part],ankles[part],cancel)]
    report.update(raw_standing_ranges=_ranges(native,_spans(native,planted)),
                  background_confirmed_ranges=_ranges(native,confirmed))
    if not confirmed:
        return np.empty((0,3)),dict(report,state='stationarity_not_proven')
    rows = np.concatenate(confirmed)
    vectors = _world_up(raw,local[rows],cameras[native[rows],:3,:3])
    return vectors,dict(report,state='measured')


def align_open_ground(world,cameras,fps,manifest,layout,video,*,model_path,size=None,summary=None,cancel=lambda:None):
    """Rotate one open shot's world basis only after grounded GVHMR witnesses agree.

    Returns copies of camera and actor arrays on adoption. Rejected candidates
    return the original objects. All exposure ranges are shot-relative [first,end).
    """
    report = dict(state='fallback_first_frame_camera',actors=[])
    if not is_open_ground(layout):
        return cameras,world,dict(report,reason='not_open_outdoor_ground')
    if not model_path or not video or len(cameras)<.5*fps:
        return cameras,world,dict(report,reason='missing_model_source_or_exposure')
    try:
        from . import previs_presence_clock
    except ImportError:
        import previs_presence_clock
    frames = len(cameras)
    exposure_map,clock = previs_presence_clock.source_samples(manifest,frames,fps,verify_legacy=False)
    report.update(clock=clock,minimum_visible_standing_frames=int(np.ceil(.5*fps)))
    if not np.any(exposure_map>=0):
        return cameras,world,dict(report,reason='source_exposure_clock_unverified')
    detector_size = np.asarray([manifest['width'],manifest['height']],float)
    size = np.asarray(size if size is not None else detector_size,float)
    scale = size/np.maximum(1.,detector_size)
    if min(detector_size)<2 or min(size)<2 or abs(scale[0]-scale[1])*min(detector_size)>2*max(scale):
        return cameras,world,dict(report,reason='source_projection_dimensions_disagree')
    separated = _track_evidence(manifest)
    accepted = {}
    summary = summary or {}
    rate = float(manifest['fps'])
    for actor in world:
        identity = str(actor.get('identity',actor['person_id']))
        row = dict(id=identity,source_track=str(actor['person_id']),runs=[])
        report['actors'].append(row)
        sources = list(_raw_sources(actor,summary))
        if not sources:
            row['state'] = 'no_unique_original_raw_run'
            continue
        for path,run in sources:
            cancel()
            try:
                raw = motion_smplx.read_cache(path)
                values,run_report = _measure_ground_run(actor,raw,path,run,exposure_map,separated,cameras,
                                                       fps,rate,size,scale,model_path,video,cancel)
            except (OSError,ValueError,KeyError,IndexError,ImportError) as exc:
                row['runs'].append(dict(cache=str(path),state='unavailable_ground_evidence',reason=str(exc)))
                continue
            row['runs'].append(run_report)
            if len(values):
                accepted.setdefault(identity,[]).append(values)
        row['state'] = 'measured' if any(run['state']=='measured' for run in row['runs']) else 'unmeasured'
    witnesses = {}
    for identity,segments in accepted.items():
        values = np.concatenate(segments)
        normal = np.median(values,axis=0)
        norm = np.linalg.norm(normal)
        if norm<1.e-6:
            return cameras,world,dict(report,reason='gravity_direction_unstable_within_actor')
        direction = normal/norm
        witnesses[identity] = direction
        for row in report['actors']:
            if row['id']==identity and row['state']=='measured':
                row['up'] = direction.tolist()
                row['p90_orientation_deviation_deg'] = float(np.percentile(
                    np.degrees(np.arccos(np.clip(values@direction,-1.,1.))),90))
    if not witnesses:
        return cameras,world,dict(report,reason='no_visible_planted_standing_actor')
    from itertools import combinations
    gaps = [dict(actors=[a,b],angle_deg=float(np.degrees(np.arccos(np.clip(x@y,-1.,1.)))))
            for (a,x),(b,y) in combinations(witnesses.items(),2)]
    report['pairwise_gravity'] = gaps
    if any(row['angle_deg']>5.+1.e-8 for row in gaps):
        return cameras,world,dict(report,reason='standing_actor_directions_disagree')
    up = _unit(np.median(list(witnesses.values()),axis=0))
    rotation = Rotation.align_vectors([[0.,0.,1.]],up[None])[0].as_matrix()
    camera = cameras.copy()
    camera[:,:3,:3] = rotation@cameras[:,:3,:3]
    camera[:,:3,3] = cameras[:,:3,3]@rotation.T
    actors = []
    for actor in world:
        new = dict(actor,root_positions=actor['root_positions']@rotation.T,
                   world_rotations=rotation@actor['world_rotations'])
        support = actor.get('support')
        if support and support.get('root') is not None:
            new['support'] = dict(support,root=(rotation@np.asarray(support['root'])).tolist())
        actors.append(new)
    report.update(state='adopted',world_up_before=up.tolist(),rotation_to_world_up=rotation.tolist(),
                  direction_tilt_deg=float(np.degrees(np.arccos(np.clip(up[2],-1.,1.)))),
                  actor_count=len(witnesses),range=[0,frames])
    return camera,actors,report

