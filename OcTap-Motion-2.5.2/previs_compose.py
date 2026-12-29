"""Compose immutable per-shot body/camera observations into native previs data."""
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation
try:
    from .storage import read_json,atomic_json,file_hash
    from . import previs_geometry as geo,previs_camera,previs_background,motion_smplx,person_identity
    from .runtime import discover_models
    from .diagnostic_performance import measured
except ImportError:
    from storage import read_json,atomic_json,file_hash
    import previs_geometry as geo,previs_camera,previs_background,motion_smplx,person_identity
    from runtime import discover_models
    from diagnostic_performance import measured


def body_rows(summary):
    """Read source runs without rewriting ALL caches or their completion data."""
    raw_summary=summary
    original=summary.get('completion',{}).get('original_result')
    if original:
        raw_summary=read_json(original,{})
        if not raw_summary.get('results') and not raw_summary.get('failures'):raise ValueError('缺少人物衔接前的原始片段，无法合成镜头动作')
    return raw_summary.get('results',[])


def unsupported_closeup(track, first, keypoints, width, height):
    """Report a frame-filling crop with no sustained anatomical anchors.

    Detector boxes and the raw pose cache use the prepared video's 30 Hz clock.
    A real leg, arm, torso or face should protect a cropped subject even when
    the rest of the body is occluded. Never judge a medium/distant subject by
    the low landmark confidence typical of small people.
    """
    count=len(keypoints)
    if count<6 or not track or width<=0 or height<=0:
        return None
    measured=np.zeros(count,dtype=bool)
    coverage=np.zeros((count,2))
    for run in track.get('runs',[]):
        boxes=run.get('boxes',[])
        start=max(first,run['first'])
        end=min(first+count,run['first']+len(boxes))
        if end<=start:
            continue
        local=slice(start-run['first'],end-run['first'])
        target=slice(start-first,end-first)
        observed=run.get('observed')
        if observed is None:
            continue
        measured[target]=np.asarray(observed[local],bool)
        box=np.asarray(boxes[local],float)
        coverage[target]=(np.minimum(box[:,2:],[width,height])-np.maximum(box[:,:2],0))/[width,height]
    if measured.sum()<max(6,count*.65):
        return None
    large=(coverage[:,0]>=.75)&(coverage[:,1]>=.78)
    if np.mean(large[measured])<.85:
        return None
    kp=np.asarray(keypoints)
    inside=(kp[:,:,0]>width*.005)&(kp[:,:,0]<width*.995)&(kp[:,:,1]>height*.005)&(kp[:,:,1]<height*.995)
    scores=np.where(inside,kp[:,:,2],0.)
    # One clear observation, or a short repeat of marginal observations,
    # takes precedence over a low average through an otherwise blurry shot.
    def anchored(threshold):
        good=scores>threshold
        face=np.sum(good[:,:5],axis=1)>=3
        chains=((5,7,9),(6,8,10),(5,11),(6,12),(13,15),(14,16))
        anchored_frame=face.copy()
        for chain in chains:
            anchored_frame|=np.all(good[:,chain],axis=1)
        return anchored_frame

    reliable=anchored(.45)
    if anchored(.62).any() or (reliable[:-1]&reliable[1:]).any():
        return None
    return dict(reason='frame-filling detail without reliable body landmarks',
                measured_frames=int(measured.sum()),frames=count,
                median_box_fraction=np.median(coverage[measured],axis=0).round(3).tolist(),
                body_evidence_frames=int(reliable.sum()))


def isolated_detail_kind(semantic):
    """A body part can be the subject of an insert containing supporting props."""
    if (semantic.get('layout') or {}).get('framing') != 'detail':
        return None
    parts = {
        'hand': (set('hand hands palm palms wrist wrists finger fingers thumb thumbs arm arms forearm forearms'.split()),
                 ('手腕','手部','手掌','手指','前臂','小臂','手臂')),
        'foot': (set('foot feet heel heels toe toes ankle ankles shoe shoes boot boots sneaker sneakers shin shins calf calves'.split()),
                 ('脚部','脚踝','脚掌','脚趾','鞋','足部','小腿')),
        'head': (set('head heads face faces eye eyes eyelid eyelids eyebrow eyebrows'.split()),
                 ('头部','人脸','面部','脸部','眼部','眼睛','眼睑','眉眼')),
    }
    body = {'person', 'people', 'man', 'woman', 'boy', 'girl', 'figure', 'torso',
            'shoulder', 'shoulders', 'chest', 'crowd'}
    found = set()
    for entity in semantic.get('entities') or []:
        description = str(entity.get('description') or '').casefold()
        words = set(re.findall(r'[a-z]+', description))
        if (entity.get('role') == 'crowd' or words & body
                or any(part in description for part in ('人物', '躯干', '肩膀', '全身'))):
            return None
        matched = {kind for kind,(english,chinese) in parts.items()
                   if words & english or any(part in description for part in chinese)}
        if not matched and entity.get('role') != 'supporting':
            return None
        found.update(matched)
    if len(found)==1:
        return found.pop()
    return 'limbs' if found=={'hand','foot'} else None


def isolated_limb_detail(semantic):
    return isolated_detail_kind(semantic) in {'hand','foot','limbs'}


def unsupported_detail_actor(actor, rows, read_pose, height):
    """Keep any credible head or torso when a detail label conflicts with a body solve."""
    error = actor.get('quality',{}).get('median_error_px')
    if (error is None or not np.isfinite(error) or error <= .20*height
            or actor.get('support') or actor.get('role_type') or actor.get('track_handoffs')):
        return False
    if len(rows)!=1 or actor.get('source_person_ids')!=[rows[0]['person_id']]:
        return False
    confidence = np.asarray(read_pose(rows[0]))[:,:,2]
    if len(confidence)<6 or not np.isfinite(confidence).all():
        return False
    face = ((confidence[:,:5]>.55).sum(axis=1)>=3) | ((confidence[:,:5]>.70).sum(axis=1)>=2)
    torso = (confidence[:,[5,6,11,12]]>.45).sum(axis=1)>=3
    return not (face|torso).any()


def confirmed_limb_edits(baseline, shot, source_hash):
    """Retain only explicit decisions for this source, cut and visibility interval."""
    if not baseline or baseline.get('source_sha256')!=source_hash:
        return {}
    rows=[s for s in baseline.get('shots',[]) if str(s['id'])==str(shot['id'])
          and (s['first'],s['end'])==(shot['first'],shot['end'])]
    if len(rows)!=1:
        return {}
    prior=rows[0].get('hand_detail') or {}
    allowed={'side':(0,1),'near_side':(0,1),'torso_facing':('profile','front','back'),
             'reach_posture':('low_outward_reach',)}
    selected={}
    for key,values in allowed.items():
        source=prior.get(key+'_source')
        if prior.get(key) in values and source in {'user_confirmed','pose_reference','user_reference'}:
            selected.update({key:prior[key],key+'_source':source})
            if key+'_evidence' in prior:
                selected[key+'_evidence']=prior[key+'_evidence']
    return selected


def source_limb_side(video, contour, earlier, shot, fps, out, cancel, *, reuse_direct=True):
    """Try the actual hand, then compare skin texture with a directly measured neighboring insert."""
    import tempfile
    try:
        from . import previs_hand_observations as hands, previs_detail
    except ImportError:
        import previs_hand_observations as hands, previs_detail
    result=hands.closeup_side(video,contour,cancel)
    if result:
        return result
    matches=[]
    with tempfile.TemporaryDirectory(prefix='hand-side-',dir=out) as temporary:
        for candidate in reversed(earlier[-3:]):
            if shot['first']-candidate['end']>4*fps:
                break
            previous=candidate.get('hand_detail') or {}
            if not previous and any(not a.get('schematic') for a in candidate.get('actors',[])):
                continue
            camera=candidate.get('unrefined_camera') or candidate.get('camera')
            if not camera:
                continue
            folder=Path(camera).parent.parent
            previous_video=folder/'input.mp4'
            if not previous_video.is_file():
                continue
            prior=previous.get('observations')
            try:
                if prior and Path(prior).is_file():
                    with np.load(prior,allow_pickle=False) as data:
                        if str(data.get('schema',''))!='octap.visible_limb_contour.v1':
                            continue
                else:
                    # Re-create a missing contour from the neighboring source in our temp directory.
                    with np.load(folder/'da3-raw.npz',allow_pickle=False) as depth:
                        prior=previs_detail.visible_limb(previous_video,depth,candidate['end']-candidate['first'],fps,
                                  Path(temporary)/('source-'+str(candidate['id'])+'.npz'),cancel,untracked=True)
            except (OSError,ValueError,KeyError,EOFError):
                continue
            if not prior:
                continue
            direct=(previous if reuse_direct and previous.get('side_evidence') and previous.get('side_source')=='source_thumb_and_palm' and previous.get('side') in (0,1)
                    else hands.closeup_side(previous_video,prior,cancel))
            if not direct:
                continue
            evidence=hands.matching_wrist(previous_video,prior,video,contour,cancel)
            if evidence:
                evidence.update(reference_shot=str(candidate['id']),reference_side_evidence=direct['side_evidence'])
                matches.append(dict(side=direct['side'],side_source='matching_source_wrist_texture',side_evidence=evidence))
    return matches[0] if matches and len({m['side'] for m in matches})==1 else {}


def adjacent_detail_color(index, nodes, cast, palette, reactions, aliases):
    """Share a display color only when the adjacent observed casts agree."""
    neighbors = [{}, {}]
    for n in nodes:
        if n['order'] not in (index-1, index+1) or not len(n['vectors']):
            continue
        key = n['shot'], n['track']['id']
        identity = cast[key]
        color = str(palette.get(key[0],{}).get(key[1]) or aliases.get(str(identity),identity))
        if key in reactions:
            color = str(reactions[key][1])
        neighbors[int(n['order'] > index)].setdefault(identity,set()).add(color)
    common = neighbors[0].keys() & neighbors[1].keys()
    if len(common)==1:
        identity, = common
        colors = neighbors[0][identity] | neighbors[1][identity]
        if len(colors)==1:
            return colors.pop()
    return None


def combine_body_runs(rows,summary,fps,omitted,identities):
    try:from .previs_tracks import combine,combine_identities
    except ImportError:from previs_tracks import combine,combine_identities
    if not omitted:
        return combine_identities(combine(rows,summary,fps),fps)
    # Completion and identity merging can both interpolate a missing interval.
    # Partition only the affected identities at unsupported runs. If a second
    # source actually observed the same identity there, its evidence wins.
    cuts={}
    covered={}
    for row in rows:
        covered.setdefault(row['identity'],set()).update(row['indices'])
    for run in omitted:
        identity=identities[run['person_id']]
        first=int(np.ceil(run['first']/30*fps))
        end=int(np.ceil(run['end']/30*fps))
        missing=[f for f in range(first,end) if f not in covered.get(identity,())]
        starts=[f for i,f in enumerate(missing) if i==0 or f>missing[i-1]+1]
        cuts.setdefault(identity,[]).extend(starts)
    # A source's own missing interval must not be filled before the other
    # source is merged, or interpolated poses can win over real overlapping ones.
    completions=[row for row in summary.get('results',[]) if not any(
        row['person_id']==run['person_id'] and row['first']<run['end'] and row['end']>run['first']
        for run in omitted)]
    groups={}
    for row in rows:
        identity=row['identity']
        interval=sum(row['indices'][0]>cut for cut in cuts.get(identity,[]))
        groups.setdefault((identity,interval),[]).append(row)
    combined=[]
    for group in groups.values():
        combined.extend(combine_identities(combine(group,{'results':completions},fps),fps))
    return combined


def selected_actors(folder, actors, identities):
    """Filter the final references; cached ALL observations still solve geometry."""
    focus=read_json(Path(folder)/'people-focus.json',{})
    if 'selected_ids' in focus:
        selected=set(focus['selected_ids'])
        global_ids={str(identities[p]) for p in selected if p in identities}
        kept=[]
        for actor in actors:
            origins=actor.get('source_person_ids')
            if origins is None:
                # Older composed assets encode the local source ID in their
                # filename. Distinct fragments can share a global identity.
                name=Path(actor.get('unrefined_data',actor.get('data',''))).stem
                parts=name.rsplit('-',1)
                if name.startswith('actor-') and len(parts)==2 and parts[1].isdigit():
                    origins=[parts[0][6:]]
            if (selected.intersection(origins) if origins is not None else actor['id'] in global_ids):
                kept.append(actor)
        return kept
    return actors


def compose(root, cancel=lambda: None, *, retake=None, baseline=None,
            height_scaling=True, height_excluded=(), block_model=None):
    ROOT=Path(root)
    BODY=Path(__file__).parent
    source=read_json(ROOT/'shots.json',{});result=dict(schema='octap-previs-1',source=source['source'],source_sha256=file_hash(source['source']),fps=source['fps'],frames=source['frames'],width=source['width'],height=source['height'],duration=source['duration'],shots=[],scope='independent per-shot world; shared body/camera coordinates',raw_shots=str(ROOT/'shots.json'))
    continuity = source.get('scene_continuity') or {}
    semantics = continuity.get('performance_candidates') or {}
    semantic_shots = {}
    if __package__:
        from .previs_semantics import SCHEMA as scene_schema
    else:
        from previs_semantics import SCHEMA as scene_schema
    if (semantics.get('schema') in (3,4,5,scene_schema) and semantics.get('source_sha256') == result['source_sha256']
            and continuity.get('cut_key') and semantics.get('cut_key') == continuity.get('cut_key')):
        semantic_shots = {str(row['shot']): row for row in semantics.get('shots', [])}
    measured_groups = {key: row.get('source_group') for key,row in semantic_shots.items()}
    with np.load(BODY/'base-bodies.npz',allow_pickle=False) as archive:
        bodies={key:archive[key] for key in ('joints','vertices')}
    try:from . import previs_identity,previs_support
    except ImportError:import previs_identity,previs_support
    nodes=[]
    folders={}
    for i,shot in enumerate(source['shots']):
        cancel()
        cached=retake is not None and i+1!=retake
        if cached:
            original=baseline['shots'][i]
            folder=Path(original.get('unrefined_camera',original['camera'])).parent.parent
        else:
            folder=ROOT/f'shot-{i+1:02d}'
        folders[str(shot['id'])]=folder
        out=folder/'composition-v6'
        if not cached:out.mkdir(exist_ok=True)
        man=read_json(folder/'people.json',{});banks=read_json(out/'appearance.json',{}) or read_json(folder/'composition-v5/appearance.json',{})
        if not banks and not cached and man and person_identity.locate():
            banks=person_identity.extract(man['prepared'],read_json(folder/'people-detections.json',[]),man['tracks'],person_identity.locate(),cancel)
        if not cached:atomic_json(out/'appearance.json',banks)
        focus=read_json(folder/'people-focus.json',{}) or {}
        primary=set(focus.get('selected_ids',[])) if focus.get('policy')=='KEY' else set()
        for track in man.get('tracks',[]):
            samples=banks.get(track['id'],[])
            nodes.append(dict(shot=shot['id'],order=i,track=track,width=man['width'],
                primary=track['id'] in primary,frames=[r.get('frame',-1) for r in samples],
                vectors=np.array([r['vector'] for r in samples]),prepared=man.get('prepared')))
    cast,cast_report=previs_identity.cluster(nodes)
    try:from . import previs_height
    except ImportError:import previs_height
    height_scales,height_report=previs_height.estimate_cast(
        source,folders,cast,enabled=height_scaling,baseline=baseline,excluded=height_excluded)
    result['height_calibration']=height_report
    atomic_json(ROOT/'height-calibration.json',height_report)
    callers,performer_changes=previs_identity.phone_performers(
        nodes,cast,semantic_shots,continuity.get('places',{}))
    if performer_changes:cast_report['recurring_callers']=performer_changes
    palette=previs_identity.principal_palette(nodes,cast,report=cast_report,cancel=cancel)
    if palette:cast_report['principal_palette']=palette
    reactions, measurements=previs_identity.reaction_colors(nodes,cast,
        lambda node:person_identity.reaction_face_bank(node['prepared'],node['track'],cancel))
    if measurements:cast_report['reaction_appearance']=measurements
    atomic_json(ROOT/'cast-evidence.json',cast_report)
    for index,shot in enumerate(source['shots']):
        if retake and index+1!=retake:continue
        cancel()
        folder=ROOT/f'shot-{index+1:02d}';out=folder/'composition-v6';out.mkdir(exist_ok=True)
        man=read_json(folder/'people.json',{});summary=read_json(folder/'people-result.json',{})
        n=shot['end']-shot['first'];fps=source['fps'];times=np.array(source['timestamps_s'][shot['first']:shot['end']])-shot['start_seconds']
        quality=read_json(out/'camera-fit.json',{})
        camera_people = previs_background.camera_input(folder/'input.mp4',man,n,fps)
        camera_cached = ((out/'camera-fit.npz').exists() and quality.get('algorithm')=='registered-depth-lens-v6'
                         and quality.get('background_evidence',{}).get('signature')
                         == camera_people['_camera_evidence']['signature'])
        # Indexing a member of an NPZ archive decompresses the entire array.
        # Load each required member once per shot before sampling many joints.
        keys=['depth','indices','processed_hw']
        if not camera_cached:keys.extend(('original_hw','extrinsics','intrinsics','depth_conf'))
        with np.load(folder/'da3-raw.npz',allow_pickle=False) as archive:
            depth={key:archive[key] for key in keys}
        if camera_cached:
            with np.load(out/'camera-fit.npz',allow_pickle=False) as fitted:
                K=fitted['K'];E=fitted['E']
        else:
            with measured(folder, '背景相机拟合'):
                K,E,trial=previs_camera.estimate(folder/'input.mp4',depth,camera_people,n,fps,cancel=cancel,diagnostic_folder=folder)
            retained = previs_camera.retained_fit(out/'camera-fit.npz',quality,trial,K,n)
            if retained is None:
                quality = dict(trial, algorithm='registered-depth-lens-v6')
                np.savez_compressed(out/'camera-fit.npz',K=K,E=E)
            else:
                K,E,quality = retained
            atomic_json(out/'camera-fit.json',quality)
        with measured(folder, '相机摇摄收尾'):
            E=previs_camera.extend_pan(folder/'input.mp4',camera_people,K,E,quality,fps,cancel)
            try:from . import previs_long_bearings
            except ImportError:import previs_long_bearings
            K,E=previs_long_bearings.recover(folder/'input.mp4',camera_people,K,E,quality,fps,cancel)
        try:from . import previs_tracking_camera
        except ImportError:import previs_tracking_camera
        with measured(folder, '移动相机复查'):
            E=previs_tracking_camera.recover(folder/'input.mp4',camera_people,K,E,quality,fps,cancel)
        try:from . import previs_dim_camera
        except ImportError:import previs_dim_camera
        with measured(folder, '暗部相机复查'):
            E,dim_focal=previs_dim_camera.recover(folder/'input.mp4',camera_people,K,E,quality,fps,cancel)
        try:from . import previs_walk_camera
        except ImportError:import previs_walk_camera
        quality.pop(previs_walk_camera.KEY,None)
        if len(source['shots'])==1 and dim_focal is None:
            previs_walk_camera.measure(folder/'input.mp4',camera_people,K,E,quality,fps,cancel)
        Ks=np.tile(K,(n,1,1))
        if 'focal_px' in quality:Ks[:,0,0]=Ks[:,1,1]=quality['focal_px']
        elif dim_focal is not None:Ks[:,0,0]=Ks[:,1,1]=dim_focal
        identities={p['id']:cast[(shot['id'],p['id'])] for p in man.get('tracks',[])}
        prepared=[];scales=[];omitted=[]
        tracks={p['id']:p for p in man.get('tracks',[])}
        rows=body_rows(summary)
        try:from . import people_pose_sampling
        except ImportError:import people_pose_sampling
        def observed_pose(row):
            path=Path(row['skeleton']).parent/'cache/input/hmr4d_results.pt'
            return people_pose_sampling.image_evidence(tracks[row['person_id']],row,motion_smplx.read_cache(path)['kp2d'])
        handoffs=previs_identity.shot_handoffs(rows,tracks,identities,cast,observed_pose,source['width'],source['height'])
        try:from . import previs_hand_insert,previs_shared_crop
        except ImportError:import previs_hand_insert,previs_shared_crop
        shared_crop=previs_shared_crop.find_handoff(rows,tracks,identities,observed_pose,source['width'],source['height'])
        if shared_crop:
            previous,following=shared_crop['previous'],shared_crop['following']
            identities[following]=identities[previous]
            handoffs[previous]=following
        hand_only=previs_hand_insert.confirmed_run(rows,tracks,observed_pose,source['width'],source['height'],folder/'input.mp4')
        previs_hand_insert.reconcile_identity(hand_only,shot['id'],nodes,cast,identities,previs_identity.similarity)
        near_crowd = {}
        if block_model == 'REFERENCE' and not (height_excluded or shared_crop or handoffs or hand_only):
            try:from . import previs_crowd_depth
            except ImportError:import previs_crowd_depth
            near_crowd = previs_crowd_depth.witnesses(man, rows, identities)
        for row in rows:
            identity=identities[row['person_id']];kind=(identity-1)%2
            height_scale=height_scales.get(str(shot['id']),{}).get(str(row['person_id']),1.)
            rest=bodies['joints'][kind]@geo.MODEL_TO_BODY
            raw_path=Path(row['skeleton']).parent/'cache/input/hmr4d_results.pt';raw=motion_smplx.read_cache(raw_path);params=raw['smpl_params_incam'];count=len(params['body_pose']);st=np.arange(count)/30+row['first']/30
            raw['kp2d']=people_pose_sampling.image_evidence(tracks[row['person_id']],row,raw['kp2d'])
            closeup=hand_only.get((row['person_id'],row['run'])) or unsupported_closeup(tracks.get(row['person_id']),row['first'],raw['kp2d'],source['width'],source['height'])
            if closeup:
                omitted.append(dict(closeup,person_id=row['person_id'],run=row['run'],first=row['first'],
                                    end=row['end'],raw=str(raw_path),raw_sha256=file_hash(raw_path)))
                continue
            local=np.tile(np.eye(3),(count,24,1,1));aa=np.c_[params['global_orient'],params['body_pose']].reshape(-1,22,3)
            local[:,:22]=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(-1,22,3,3)
            local=geo.smooth_local_rotations(local,keypoints=raw['kp2d'])
            source_rest,_=motion_smplx.model_reference(discover_models()['smplx']['path'],params['betas'])
            oldroot=params['transl']+source_rest[0]
            face=bodies['vertices'][kind][[332,2800,6260,583,4071]]@geo.MODEL_TO_BODY
            target_K=geo.sample_vectors(times,Ks,st)
            runs=tracks[row['person_id']].get('runs', [])
            run=runs[row['run']] if 0 <= row['run'] < len(runs) else {}
            def scene_steady(start, count):
                return geo.steady_scene_depth(depth,run,row['first'],start,count,source['width'],source['height'],fps) if run else False
            rotations,roots,report=geo.reframe_body(local,rest,oldroot,raw['K_fullimg'],target_K,raw['kp2d'],source['width'],source['height'],face,scene_steady,body_scale=height_scale,
                                                    crowd=near_crowd.get((row['person_id'],row['run'])))
            report.update(pose_modified=True,pose_policy='bounded temporal denoise; inverted legs checked against visible joints; raw results retained')
            positions=previs_support.joint_positions(rotations,roots,rest*height_scale)
            visible_first=shared_crop['first'] if shared_crop and row['person_id']==shared_crop['following'] else row['first']
            for i,t in enumerate(st):
                if i%8 or row['first']+i<visible_first:continue
                di=int(np.argmin(abs(depth['indices']/fps-t)));joints=geo.SMPL;obs=raw['kp2d'][i,geo.COCO]
                for j,ob in zip(joints,obs):
                    if ob[2]<.5 or not 1<ob[0]<source['width']-1 or not 1<ob[1]<source['height']-1:continue
                    x=int(ob[0]/source['width']*depth['processed_hw'][1]);y=int(ob[1]/source['height']*depth['processed_hw'][0]);z=depth['depth'][di,y,x]
                    if z>0:scales.append(float(positions[i,j,2]/z))
            # Never clamp a short raw cache across the rest of a completed track.
            keep=(times>=visible_first/30-.02)&(times<min(row['end']/30,st[-1]+1/30))
            if not keep.any():continue
            ix=np.flatnonzero(keep);sample=times[ix]
            sampled_roots=geo.sample_vectors(st,roots,sample)
            if quality.get(previs_camera.ROTATION_GAPS_KEY):
                try:from . import previs_crop_motion
                except ImportError:import previs_crop_motion
                sampled_roots,crop_motion=previs_crop_motion.stabilize(sampled_roots,ix,Ks,raw['kp2d'],run,fps,
                    folder/'input.mp4',source['width'],source['height'],quality[previs_camera.ROTATION_GAPS_KEY],cancel)
                if crop_motion:report['cropped_root_optical_support']=crop_motion
            sampled_rotations=geo.sample_rotations(st,rotations,sample)
            if len(rows)==1 and not tracks[row['person_id']].get('role_type'):
                try:from . import previs_root_stability
                except ImportError:import previs_root_stability
                observed=previs_root_stability.source_points(man,row,run,source['width'],source['height'],fps,n)
                if observed is not None:
                    local_joints=previs_support.joint_positions(sampled_rotations,np.zeros_like(sampled_roots),rest*height_scale)
                    sampled_roots,root_review=previs_root_stability.refit(local_joints[:,geo.SMPL],sampled_roots,
                        Ks[ix],observed[ix],source['width'],source['height'],fps)
                    if root_review:report['source_root_stability']=root_review
            prepared.append(dict(identity=identity,kind=kind,indices=ix,rotations=sampled_rotations,roots=sampled_roots,raw_path=str(raw_path),raw_hash=file_hash(raw_path),report=report,person_id=row['person_id'],run=row['run'],source_first=row['first'],height_scale=height_scale))
            if report.get('portrait_depth_ranges') and run:
                try:from . import previs_portrait_framing
                except ImportError:import previs_portrait_framing
                start=row['first']-run['first']
                boxes=run.get('boxes',())[start:start+count]
                framing=previs_portrait_framing.edge_profile(raw['kp2d'],boxes,source['height'])
                if framing is not None:
                    prepared[-1]['edge_profile']=np.column_stack((ix,geo.sample_vectors(st,framing,sample))).tolist()
            if row['person_id'] in handoffs:
                prepared[-1]['handoff_to']=handoffs[row['person_id']]
        source_people={p['raw_path']:p['person_id'] for p in prepared}
        try:from .previs_visibility import cutaway_gaps
        except ImportError:from previs_visibility import cutaway_gaps
        cutaways=cutaway_gaps(summary,tracks,source['width'],source['height'],folder/'people-input.mp4')
        # A face-only recovery has measured visibility endpoints. A full-body
        # completion cannot establish that the face stayed in view in the gap.
        bounded={ident for ident,track in tracks.items() if track.get('role_type')=='low_light_human'}
        if bounded:
            partial=[row for row in prepared if row['person_id'] in bounded]
            prepared=combine_body_runs([row for row in prepared if row['person_id'] not in bounded],
                                       summary,fps,omitted+cutaways,identities)+partial
        else:
            prepared=combine_body_runs(prepared,summary,fps,omitted+cutaways,identities)
        scale=float(np.median(scales)) if scales else 1.;E[:,:3,3]*=scale
        E,support,support_quality=previs_support.solve(prepared,K,E,fps,folder/'input.mp4',camera_people,cancel)
        quality.update(support_quality);atomic_json(out/'camera-fit.json',quality)
        _,_,cameras=geo.world_from_camera(np.tile(np.eye(3),(n,1,1,1)),np.zeros((n,3)),E)
        world=[];level=None
        for p in prepared:
            wr,wp,_=geo.world_from_camera(p['rotations'],p['roots'],E[p['indices']]);item=dict(p,world_rotations=wr,root_positions=wp)
            if support and p['person_id']==support['person_id'] and p['run']==support['run']:
                item['root_positions'],item['support']=previs_support.anchor(wp,p['indices'],support)
            world.append(item)
        try:from . import previs_group_ground
        except ImportError:import previs_group_ground
        layout = semantic_shots.get(str(shot['id']), {}).get('layout')
        open_ground = previs_group_ground.is_open_ground(layout)
        if support and not open_ground:
            level=previs_support.ground_frame(world,bodies)
            if level is not None:
                cameras=level@cameras
                for p in world:
                    p['world_rotations']=np.einsum('ij,tkjl->tkil',level[:3,:3],p['world_rotations'])
                    p['root_positions']=p['root_positions']@level[:3,:3].T+level[:3,3]
                    if p.get('support'):p['support']['root']=(level[:3,:3]@p['support']['root']+level[:3,3]).tolist()
                    from scipy.ndimage import gaussian_filter1d
                    positions=previs_support.joint_positions(p['world_rotations'],p['root_positions'],(bodies['joints'][p['kind']]@geo.MODEL_TO_BODY)*p.get('height_scale',1.))
                    correction=gaussian_filter1d(np.clip(.07-np.min(positions[:,[7,8],2],axis=1),-.3,.3),max(1.,fps/8))
                    if p.get('support'):
                        s=p['support'];distance=np.maximum(s['first']-p['indices'],p['indices']-s['last']).clip(0)
                        blend=np.clip(distance/(fps*.5),0,1);correction*=blend*blend*(3-2*blend)
                    p['root_positions'][:,2]+=correction
        cameras,world,pan_reference=previs_support.pan_support(world,cameras,bodies,fps,quality)
        if pan_reference:quality['pan_reference']=pan_reference;atomic_json(out/'camera-fit.json',quality)
        try:from . import previs_stance_support
        except ImportError:import previs_stance_support
        cameras,stance=previs_stance_support.solve(
            world,cameras,Ks,bodies,fps,quality,folder/'input.mp4',depth,scale,source['width'],source['height'],cancel)
        if not open_ground and not support and not stance and not pan_reference:
            cameras,stance=previs_group_ground.solve(world,cameras,Ks,bodies,depth,scale,
                                                      (source['width'],source['height']),fps)
        try:
            from . import people_contact_groups, previs_contact_performance
        except ImportError:
            import people_contact_groups
            import previs_contact_performance
        local_cast = [dict(id=str(p['person_id']),source_person_ids=[str(p['person_id'])]) for p in world]
        contact_groups = people_contact_groups.output_clock(
            man.get('contact_groups', ()), man, n, fps, local_cast) if man.get('tracks') else []
        if (block_model=='REFERENCE' and len(world)>=4 and not open_ground and not contact_groups
                and not pan_reference and not support and not stance and level is None):
            try:from . import previs_group_floor
            except ImportError:import previs_group_floor
            row_fit=previs_group_floor.align(world,cameras,Ks,man,bodies,fps,
                                             (source['width'],source['height']),
                                             video=folder/'input.mp4',cancel=cancel)
            if row_fit:
                cameras,world,stance=row_fit
        if (block_model=='REFERENCE' and not open_ground and not contact_groups
                and not pan_reference and not support and not stance and level is None):
            try:from . import previs_pan_height
            except ImportError:import previs_pan_height
            altitude=previs_pan_height.align(world,cameras,bodies,fps,layout)
            if altitude is not None:
                cameras,stance=altitude
        if contact_groups and not block_model:
            semantic = read_json(folder/'job.json', {}).get('world_cast', {})
            try:
                cameras, world, contact_groups, contact_review = previs_contact_performance.solve(
                    world, cameras, Ks, bodies, fps, man, contact_groups,
                    observations=dict(temporal=semantic.get('temporal_observations', ()),
                                      shot_first=shot['first'], video=str(folder/'input.mp4'),
                                      width=source['width'], height=source['height']))
            except (OSError, ValueError, KeyError, FloatingPointError, np.linalg.LinAlgError) as error:
                contact_review = dict(state='reverted', reason=str(error))
            atomic_json(out/'contact-performance.json', contact_review)
        orientation = None
        if open_ground:
            cameras,world,orientation = previs_group_ground.align_open_ground(
                world,cameras,fps,man,layout,folder/'input.mp4',
                model_path=discover_models().get('smplx',{}).get('path'),
                size=(source['width'],source['height']),summary=summary,cancel=cancel)
            if (block_model=='REFERENCE' and not stance and not support and not pan_reference
                    and not contact_groups and level is None):
                try:from . import previs_group_roll
                except ImportError:import previs_group_roll
                recovered=previs_group_roll.recover_unplanted(world,cameras,Ks,man,fps,orientation)
                if recovered:
                    cameras,orientation=recovered
            atomic_json(out/'gravity-orientation.json',orientation)
        elif (block_model=='REFERENCE' and not stance and not support and not pan_reference
              and not contact_groups and level is None):
            try:from . import previs_approach_level
            except ImportError:import previs_approach_level
            approach=previs_approach_level.align(world,cameras,Ks,man,layout,source['height'])
            if not approach:
                try:from . import previs_group_roll
                except ImportError:import previs_group_roll
                approach=previs_group_roll.align(world,cameras,Ks,man,fps)
            if approach:
                cameras,orientation=approach
                atomic_json(out/'gravity-orientation.json',orientation)
        if block_model:
            try:from . import previs_heading_guard, previs_contact_construct
            except ImportError:import previs_heading_guard, previs_contact_construct
            world, heading_review = previs_heading_guard.apply(
                world, cameras, man, {'results': rows}, (source['width'], source['height']), fps)
            atomic_json(out/'heading-guard.json', heading_review)
            if contact_groups:
                semantic = read_json(folder/'job.json', {}).get('world_cast', {})
                cameras, world, contact_groups, contact_review = previs_contact_construct.solve(
                    world,cameras,Ks,bodies,fps,man,contact_groups,
                    dict(temporal=semantic.get('temporal_observations',()), semantic=semantic_shots.get(str(shot['id']), {}),
                         shot_first=shot['first'], width=source['width'], height=source['height']),block_model)
                atomic_json(out/'contact-performance.json',contact_review)
        # Individual framing uses only the intervals the group does not own.
        for p in world:
            contact=tracks[p['person_id']].get('contact_head_evidence')
            if not contact:
                continue
            try:from .people_contact_identity import fit_root
            except ImportError:from people_contact_identity import fit_root
            ix=p['indices'];kind=p['kind']
            with np.load(BODY/'base-bodies.npz',allow_pickle=False) as archive:
                head=bodies['vertices'][kind,archive['weights'][:,15]>.5]@geo.MODEL_TO_BODY
            original=p['root_positions']
            fitted=fit_root(contact,ix,original,p['world_rotations'],cameras[ix],Ks[ix],
                            bodies['joints'][kind]@geo.MODEL_TO_BODY*p.get('height_scale',1.),head*p.get('height_scale',1.),(source['width'],source['height']),fps)
            keep=np.zeros(len(ix),bool)
            for group in contact_groups:
                if str(p['person_id']) in group['members']:
                    for first,end in (group.get('transition_ranges') or group.get('adopted_ranges', ())):
                        keep |= (ix>=first)&(ix<end)
            p['root_positions']=np.where(keep[:,None],original,fitted)
        if any(len(group['members'])==2 for group in contact_groups):
            try:from . import previs_closeint_contact
            except ImportError:import previs_closeint_contact
            world, contact_groups, pair_review = previs_closeint_contact.apply(
                world,cameras,man,contact_groups,folder,fps,cancel=cancel)
            atomic_json(out/'closeint-contact.json',pair_review)
        if block_model and any(group.get('construction_ranges') for group in contact_groups):
            root_steps = {}
            for p in world:
                ix = p['indices']
                holds = [span for group in contact_groups if str(p['person_id']) in group['members']
                         for span in group.get('construction_ranges', ())]
                if holds:
                    p['root_positions'] = previs_contact_construct.limit_root_steps(p['root_positions'],ix,holds)
                    motion = np.linalg.norm(np.diff(p['root_positions'],axis=0),axis=1)
                    root_steps[str(p['person_id'])] = float((motion/np.maximum(1,np.diff(ix))).max(initial=0.))
            contact_review['whole_shot_root_max_step_m'] = root_steps
            atomic_json(out/'contact-performance.json',contact_review)
        actors=[]
        for p in world:
            wr=p['world_rotations'];wp=p['root_positions'];name=f"actor-{p['person_id']}-{p['run']}"
            protected = np.zeros(len(p['indices']),bool)
            for group in contact_groups:
                if str(p['person_id']) in group['members']:
                    for first,end in (*group.get('adopted_ranges', ()),*group.get('closeint_ranges', ()),
                                      *group.get('transition_ranges', ())):
                        protected |= (p['indices']>=first)&(p['indices']<end)
            try:from .previs_block_motion import retarget
            except ImportError:from previs_block_motion import retarget
            br=None;cached_report=read_json(out/(name+'-quality.json'),{})
            if (out/(name+'.npz')).is_file():
                with np.load(out/(name+'.npz'),allow_pickle=False) as cached:
                    if 'block_rotations' in cached and np.array_equal(cached['world_rotations'],wr) and cached_report.get('block_resource')==file_hash(BODY/'previs-block.npz') and cached_report.get('block_algorithm')=='rigid-clearance-v2':
                        br=cached['block_rotations'];breport=cached_report['block_adaptation']
            if br is None:
                with np.load(BODY/'previs-block.npz',allow_pickle=False) as block:
                    height=float(np.ptp(bodies['vertices'][p['kind'],:,2]))
                    # Retarget in the original camera gauge, so moving the
                    # camera cannot change arm clearance or temporal filtering.
                    pose=wr
                    if support:
                        turn=geo.CAMERA_TO_BLENDER@E[p['indices'],:3,:3].transpose(0,2,1)@geo.CAMERA_TO_BLENDER.T
                        if level is not None:turn=level[:3,:3]@turn
                        if orientation and 'rotation_to_world_up' in orientation:
                            turn=np.asarray(orientation['rotation_to_world_up'])@turn
                        pose=geo.CAMERA_TO_BLENDER@p['rotations']
                        stage_owned=protected.copy()
                        for first,end in p.get('heading_guard_ranges',()):
                            stage_owned|=(p['indices']>=first)&(p['indices']<end)
                        pose[stage_owned]=turn[stage_owned,None].swapaxes(-1,-2)@wr[stage_owned]
                    br,breport=retarget(pose,block['joints']*height,block['vertices']*height,block['weights'],bodies['joints'][p['kind']])
                    if support:
                        br=np.einsum('tij,tkjl->tkil',turn,br)
            p['report']['block_adaptation']=breport
            p['report']['block_resource']=file_hash(BODY/'previs-block.npz')
            p['report']['block_algorithm']='rigid-clearance-v2'
            vals=[e for e in p['report']['median_error_px'] if e is not None]
            actors.append(dict(id=str(p['identity']),kind=f"BASE_{p['kind']+1}",data=str(out/(name+'.npz')),raw=p['raw_path'],raw_sha256=p['raw_hash'],quality=dict(median_error_px=float(np.median(vals)) if vals else None,unobserved_frames=sum(v<3 for v in p['report']['visible_joints']))))
            actors[-1]['height_scale']=float(p.get('height_scale',1.))
            actors[-1]['source_person_ids']=sorted({p['person_id']}|{source_people[r['path']] for r in p.get('raw_segments',[]) if r['path'] in source_people})
            if p.get('edge_profile') and not p.get('raw_segments') and not p.get('support'):
                actors[-1]['edge_profile']=p['edge_profile']
            if tracks[p['person_id']].get('contact_pair_view'):
                actors[-1]['contact_pair_view']=tracks[p['person_id']]['contact_pair_view']
            if tracks[p['person_id']].get('role_type') == 'anthropomorphic':
                actors[-1]['role_type'] = 'anthropomorphic'
            elif tracks[p['person_id']].get('role_type') == 'low_light_human':
                actors[-1]['low_light_pose'] = tracks[p['person_id']]['pose_observations']
            actors[-1]['color_id']=str(cast_report.get('color_aliases',{}).get(str(p['identity']),p['identity']))
            if len(actors[-1]['source_person_ids'])==1:
                phone=callers.get((shot['id'],p['person_id']))
                if phone:
                    actors[-1]['phone_performance']=phone
                display=palette.get(shot['id'],{}).get(p['person_id'])
                if display:actors[-1]['display_color_id']=display
                reaction=reactions.get((shot['id'],p['person_id']))
                if reaction:
                    actors[-1]['color_id'],actors[-1]['display_color_id']=reaction
            if p.get('track_handoffs'):actors[-1]['track_handoffs']=p['track_handoffs']
            if p.get('raw_segments'):actors[-1].update(raw_segments=p['raw_segments'],gap_frames=p['report']['gap_frames'])
            if p.get('support'):actors[-1]['support']=p['support']
            if (block_model=='REFERENCE' and len(world)==1 and not contact_groups
                    and not p.get('support') and not p.get('raw_segments')
                    and not p.get('track_handoffs') and not p.get('edge_profile')):
                try:from . import previs_seat_event
                except ImportError:import previs_seat_event
                points=previs_seat_event.source_points(tracks.get(p['person_id']),p['indices'])
                if points is not None:
                    rest=bodies['joints'][p['kind']]@geo.MODEL_TO_BODY*p.get('height_scale',1.)
                    joints=previs_support.joint_positions(wr,wp,rest)
                    event=previs_seat_event.detect(joints,p['indices'],fps,layout,points,
                                                  semantic=semantic_shots.get(str(shot['id']),{}))
                    if event:
                        actors[-1]['seat_event']=event
                        if (not (retake or omitted or cutaways or summary.get('failures') or stance
                                 or level is not None or shared_crop or support or pan_reference)
                                and len(man.get('tracks',()))==1
                                and abs(float(p.get('height_scale',1.))-1.)<1.e-4):
                            adjusted=previs_seat_event.seat_view(
                                folder/'input.mp4',depth,cameras,Ks,wr,wp,br,joints,p['indices'],
                                points,event,layout,orientation,(source['width'],source['height']),
                                (man['width'],man['height']),cancel,output=out)
                            if adjusted is not None:
                                cameras,wr,wp,br,orientation,view=adjusted
                                actors[-1]['seat_view']=view
                                atomic_json(out/'gravity-orientation.json',orientation)
            np.savez_compressed(out/(name+'.npz'),indices=p['indices'],world_rotations=wr,root_positions=wp,block_rotations=br)
            atomic_json(out/(name+'-quality.json'),p['report'])
        suppress_body_proxy=read_json(folder/'people-role-evidence.json',{}).get('suppress_body_proxy',False)
        failures=summary.get('failures',[])
        body_recovery=None
        if failures:
            try:from . import previs_body_fallback
            except ImportError:import previs_body_fallback
            selected=set(read_json(folder/'people-focus.json',{}).get('selected_ids',tracks))
            fallback,body_recovery=previs_body_fallback.recover(
                folder,out,failures,rows,tracks,identities,cast_report.get('color_aliases',{}),
                bodies,cameras,Ks,fps,actors,selected,cancel)
            actors.extend(fallback)
        detail_kind = isolated_detail_kind(semantic_shots.get(str(shot['id']),{}))
        rejected_detail_body = None
        if (detail_kind in {'hand','foot','limbs'} and len(actors)==1 and not failures and not omitted
                and unsupported_detail_actor(actors[0],rows,observed_pose,source['height'])):
            rejected_detail_body = dict(id=actors[0]['id'],median_error_px=actors[0]['quality']['median_error_px'])
            actors=[]
        limb_detail_only = not actors and bool(detail_kind)
        suppress_body_proxy = suppress_body_proxy or limb_detail_only
        hand_detail = None
        if not actors and not omitted and not failures and result['shots']:
            previous_shot = result['shots'][-1]
            neighbors = previous_shot['actors']
            if len(neighbors) == 1 and neighbors[0].get('role_type') == 'anthropomorphic':
                actor = neighbors[0]
                with np.load(actor['data'], allow_pickle=False) as motion:
                    indices = motion['indices']
                last = actor.get('presence',{}).get('visible_range',[indices[0],indices[-1]+1])[1]
                if previous_shot['end']-previous_shot['first']-last < fps*.25:
                    try:from . import previs_paw_observe
                    except ImportError:import previs_paw_observe
                    detail = previs_paw_observe.observe(folder/'input.mp4',out/'visible-hand.npz',n,fps,cancel)
                    if detail:
                        hand_detail = dict(observations=detail,id=actor['id'],
                                           color_id=actor.get('color_id',actor['id']),kind=actor['kind'])
        detail_review={}
        if not actors and not omitted and not failures and not suppress_body_proxy and not hand_detail:
            try:from .previs_schematic import partial
            except ImportError:from previs_schematic import partial
            history=read_json(folder/'people-detections.json',[])
            schematic=partial(history,n,fps,K,bodies['joints'][0]@geo.MODEL_TO_BODY,folder/'input.mp4',review=detail_review)
            rotated=None
            if schematic:
                try:from . import previs_partial_pose
                except ImportError:import previs_partial_pose
                rotated=previs_partial_pose.observe(folder,n,fps,cancel)
                if rotated is not None:schematic=previs_partial_pose.fit(rotated,K,bodies['joints'][0]@geo.MODEL_TO_BODY,fps)
            if schematic:
                wr,wp,_=geo.world_from_camera(schematic['rotations'],schematic['roots'],E[schematic['indices']])
                path=out/'schematic.npz';np.savez_compressed(path,indices=schematic['indices'],world_rotations=wr,root_positions=wp)
                actors.append(dict(id='0',kind='BASE_1',data=str(path),schematic=True,raw=str(folder/'people-detections.json'),raw_sha256=file_hash(folder/'people-detections.json'),quality=dict(median_error_px=None,unobserved_frames=0,mode=schematic['mode'])))
                # Inherit appearance colour through a partial insert, while
                # retaining its explicit unresolved/schematic identity.
                prepared_video=folder/'people-input.mp4'
                if prepared_video.exists() and person_identity.locate():
                    appearance_tracks=[dict(id=str(i)) for i in sorted({int(r['id']) for rows in history for r in rows})]
                    bank=read_json(out/'partial-appearance.json',{})
                    if not bank:
                        bank=person_identity.extract(str(prepared_video),history,appearance_tracks,person_identity.locate(),cancel);atomic_json(out/'partial-appearance.json',bank)
                    if rotated is not None:
                        bank=read_json(out/'partial-upright-appearance.json',{})
                        if not bank:
                            bank=person_identity.extract(folder/'partial-upright.avi',[[dict(id=0,box=[0,0,128,256],confidence=1.)]]*n,[dict(id='0')],person_identity.locate(),cancel)
                            atomic_json(out/'partial-upright-appearance.json',bank)
                    vectors=np.array([r['vector'] for rows in bank.values() for r in rows])
                    scores=[(previs_identity.similarity(vectors,node['vectors']),cast[(node['shot'],node['track']['id'])]) for node in nodes]
                    if scores and max(scores)[0]>.48:actors[-1]['color_id']=str(max(scores)[1]);actors[-1]['quality']['color_similarity']=max(scores)[0]
        np.savez_compressed(out/'camera.npz',camera_to_world=cameras,intrinsics=K,intrinsics_frames=Ks,timestamps_s=times)
        shot_result=dict(shot,actors=actors,camera=str(out/'camera.npz'),quality=str(out/'camera-fit.json'),metric_scale=float(scale),scale_source='body proportions' if scales else 'arbitrary scene scale',limitations=[])
        if len(actors)==1 and not failures and not omitted and not hand_detail:
            actor=actors[0];track_ids=actor.get('source_person_ids',[])
            error=actor.get('quality',{}).get('median_error_px')
            if len(track_ids)==1 and track_ids[0] in tracks and error is not None and error>.12*source['height']:
                try:from . import previs_presence,previs_portrait_framing
                except ImportError:import previs_presence,previs_portrait_framing
                track=tracks[track_ids[0]]
                boxes=previs_presence.observed_boxes(track,np.arange(n),man['fps'],fps)
                with np.load(actor['data'],allow_pickle=False) as pose:
                    size=(source['width'],source['height'])
                    frontal=(previs_portrait_framing.restore(pose,actor,track,boxes,cameras,Ks,fps,
                             size,man['fps'],extreme=True) if error>.12*source['width'] else None)
                    framed=(frontal[0] if frontal else previs_portrait_framing.profile_framing(
                            shot_result,actor,pose,boxes,cameras,Ks,size,fps))
                if framed is not None:
                    path=out/'face-closeup.npz'
                    np.savez_compressed(path,**framed)
                    actor['data']=str(path);actor['quality']['framing']='observed frontal face close-up' if frontal else 'measured profile close-up'
                    shot_result['limitations'].append('face framing observed; body outside the shot')
        if shared_crop:shot_result['shared_crop_handoff']=shared_crop
        if orientation:
            shot_result['gravity_orientation'] = orientation
            if orientation.get('seat_floor') is not None:
                shot_result['ground_z']=orientation['seat_floor']
        if stance and not (orientation and 'rotation_to_world_up' in orientation):
            shot_result['stance_support']=stance
            if 'ground_z' in stance:
                shot_result['ground_z']=stance['ground_z']
        if cutaways:shot_result['cutaway_gaps']=cutaways
        if body_recovery is not None:
            shot_result['body_recovery']=body_recovery
            if body_recovery['fallback_runs']:
                shot_result['limitations'].append('2D pose fallback for failed 3D runs; depth and hidden parts approximate')
        if hand_detail:
            shot_result['hand_detail'] = hand_detail
        elif limb_detail_only:
            shot_result['limb_detail_pending'] = True
            shot_result['detail_kind'] = detail_kind
            shot_result['limitations'].append('局部特写待校正')
            if rejected_detail_body:
                shot_result['rejected_detail_body'] = rejected_detail_body
        if any(t.get('role_type') == 'anthropomorphic' for t in tracks.values()):
            shot_result['role_manifest'] = str(folder/'people.json')
        if omitted:
            shot_result['omitted_body_runs']=omitted
            shot_result['limitations'].append('full-body pose unavailable in extreme detail crop')
            if not actors and not limb_detail_only:
                try:from . import previs_detail
                except ImportError:import previs_detail
                proxy=previs_detail.build(folder/'input.mp4',depth,cameras,Ks,scale,
                                          out/'contact-anatomy-v1.npz',cancel)
                if proxy:
                    shot_result['detail_proxy']=proxy
        if not omitted and not failures and not suppress_body_proxy and not hand_detail:
            try:from . import previs_partial
            except ImportError:import previs_partial
            fragments=previs_partial.fragmented_legs(actors,rows,observed_pose,n,fps,source['width'],source['height'])
            observations=None;matched=None
            partial_file=folder/'partial-observed.npz'
            if actors and not fragments and block_model=='REFERENCE' and not contact_groups:
                try:from . import previs_partial_shins
                except ImportError:import previs_partial_shins
                detail=previs_partial_shins.observe(folder,out,actors,rows,observed_pose,n,fps,
                                                     source['width'],source['height'],cancel)
                if detail:
                    observations,partial_report,matched,partial_file=detail
            if not actors or fragments:
                observations,partial_report=previs_partial.observe(folder,n,fps,nodes,cast,cancel,match_appearance=not actors)
                if fragments and observations is not None:
                    matched=previs_partial.match_fragments(fragments,observations,fps,source['width'])
                    if matched:
                        partial_report=dict(partial_report,color_ids=[int(a['color_id']) for a in matched],identity_source='overlapping measured ankles')
                    else:
                        observations=None
            if observations is not None:
                floor=float(np.median(cameras[:,2,3]))-.6
                priors={}
                for previous in reversed(baseline['shots'][:index] if retake else result['shots']):
                    for actor in previous['actors']:
                        ident=int(actor.get('color_id',actor['id']))
                        if ident not in priors and not actor.get('schematic'):
                            with np.load(actor['data']) as pose:priors[ident]=pose['world_rotations'][-1]
                kinds=[int(a['kind'][-1])-1 for a in matched] if matched else [0]*len(observations['kp'])
                rests=bodies['joints'][kinds]@geo.MODEL_TO_BODY
                if matched:floor=previs_partial.insert_floor(observations,cameras,K,rests)
                completed=previs_partial.complete(observations,partial_report,cameras,K,floor,rests,priors)
                with np.load(BODY/'previs-block.npz') as block:
                    heights=np.ptp(bodies['vertices'][kinds,:,2],axis=1)
                    block_rest=block['joints'][None,:,:]*heights[:,None,None]@geo.MODEL_TO_BODY
                blocks=previs_partial.complete(observations,partial_report,cameras,K,floor,block_rest,priors)
                points=[]
                restored=[]
                for pi,(p,b) in enumerate(zip(completed,blocks)):
                    path=out/f"partial-full-{p['identity']}.npz"
                    np.savez_compressed(path,indices=p['indices'],world_rotations=p['world_rotations'],root_positions=p['root_positions'],block_rotations=b['world_rotations'],block_root_positions=b['root_positions'])
                    a=dict(id=str(p['identity']),color_id=str(p['identity']),kind='BASE_1',data=str(path),schematic=True,complete_partial=True,raw=str(partial_file),raw_sha256=file_hash(partial_file),quality=dict(median_error_px=None,unobserved_frames=n,mode='visible legs; complete hidden body from adjacent pose',prior_used=p['prior_used']))
                    if matched:
                        original=matched[pi]
                        a.update(id=original['id'],kind=original['kind'],source_person_ids=original['source_person_ids'],unrefined_data=original['data'])
                    restored.append(a)
                    points.extend(p['points'].reshape(-1,3).tolist())
                actors=restored;shot_result['actors']=actors
                shot_result.update(partial_points=points,partial_report=partial_report,ground_z=floor)
                shot_result['limitations'].append('observed 2D feet; approximate depth; hidden upper body completed from adjacent pose')
        # Do this after every full/partial fallback. Reusing an ALL body cache
        # must retain its original scale/support/camera solve, while omitted
        # actors cannot reappear through an appearance or schematic fallback.
        framing_focus=read_json(folder/'people-focus.json',{}) or {}
        if omitted or framing_focus.get('suppressed_ids'):
            # A real person omitted by the user's cast choice still influences
            # framing. An independently verified static edge fixture does not.
            fixture=(framing_focus.get('edge_presence') or {}).get('track')
            count=len(man.get('tracks',[]))
            if fixture is not None and str(fixture) in map(str,framing_focus.get('suppressed_ids',())):
                count=sum(str(row.get('id'))!=str(fixture) for row in man.get('tracks',[]))
            shot_result['framing_actor_count']=max(len(actors),count)
        actors=selected_actors(folder,actors,identities);shot_result['actors']=actors
        if len(actors)==1 and actors[0].get('quality',{}).get('mode')=='partial detection path; articulation not reconstructed':
            try:from . import previs_short_face
            except ImportError:import previs_short_face
            face=previs_short_face.tracked_closeup(source['source'],shot['first'],n,fps,
                                                    read_json(folder/'people-detections.json',[]),cancel)
            if face is not None:
                actor=actors[0]
                portrait=previs_short_face.portrait(out/'partial-face.npz',face,cameras,Ks,bodies)
                for key in ('short_face','quality','data'):
                    actor[key]=portrait[key]
                shot_result['limitations'].append('tracked closeup; offscreen pose unresolved')
        if (not actors and 2<=n<=min(10,np.ceil(.35*fps)) and not omitted and not failures and
                not suppress_body_proxy and not shot_result.get('detail_proxy') and not hand_detail):
            focus=read_json(folder/'people-focus.json',{})
            if not focus.get('suppressed_ids') and ('selected_ids' not in focus or focus['selected_ids'] or not man.get('tracks')):
                try:from . import previs_short_face
                except ImportError:import previs_short_face
                observed=previs_short_face.observe(source['source'],shot['first'],n,fps,(source['width'],source['height']),cancel)
                if observed is not None:
                    actors.append(previs_short_face.portrait(out/'short-face.npz',observed,cameras,Ks,bodies))
                    shot_result['limitations'].append('short insert: tracked face; hidden pose and identity unresolved')
        focus = read_json(folder/'people-focus.json', {})
        if (not omitted and not failures and not suppress_body_proxy and not hand_detail
                and not shot_result.get('detail_proxy') and not focus.get('suppressed_ids')
                and ('selected_ids' not in focus or focus['selected_ids'] or not tracks)):
            try:from . import previs_dim_faces
            except ImportError:import previs_dim_faces
            portraits = previs_dim_faces.recover(folder, out, actors, bodies, cameras, Ks, fps, cancel,
                                                 source=source['source'], first=shot['first'])
            actors.extend(portraits)
            if portraits:
                shot_result['limitations'].append('Low-light faces measured in source frames; occluded joints approximate.')
            try:from . import previs_dark_performer
            except ImportError:import previs_dark_performer
            empty_source=[]
            recovered = previs_dark_performer.recover(folder, out, actors, bodies, cameras, Ks, fps, cancel,
                                                      source=source['source'], first=shot['first'], empty_source=empty_source)
            actors.extend(recovered)
            if recovered:
                shot_result['limitations'].append('Dark foreground tracked from source pixels; hidden pose and depth approximate.')
            if not actors:
                try:from . import previs_rotated_source_face
                except ImportError:import previs_rotated_source_face
                faces=previs_rotated_source_face.recover(folder,out,bodies,cameras,Ks,fps,cancel,source['source'],shot['first'])
                if faces:
                    actors.extend(faces)
                    shot_result['limitations'].append('Turning face measured on source exposures; occluded body and depth approximate.')
            if not actors and empty_source:
                try:from . import previs_dim_source_evidence
                except ImportError:import previs_dim_source_evidence
                recovered=previs_dim_source_evidence.recover_empty(
                    empty_source[0],out,bodies,cameras,Ks,fps,cancel)
                actors.extend(recovered)
                if recovered:
                    shot_result['limitations'].append('Low-light body confirmed in source crops; hidden pose and depth approximate.')
        weak_single_body = (
            n == 1 and len(actors) == 1 and not actors[0].get('short_face')
            and (actors[0].get('quality', {}).get('median_error_px') or 0.) > .06 * source['height']
        )
        if ((not actors or weak_single_body) and not omitted and not failures and not hand_detail and not shot_result.get('detail_proxy')
                and detail_kind in {None,'head'} and (not suppress_body_proxy or detail_kind=='head')
                and not focus.get('suppressed_ids') and ('selected_ids' not in focus or focus['selected_ids'] or not tracks)):
            try:from . import previs_short_face
            except ImportError:import previs_short_face
            face=previs_short_face.tracked_closeup(source['source'],shot['first'],n,fps,
                read_json(folder/'people-detections.json',[]),cancel,require_person_box=False,
                source_pts=source.get('source_pts_s',source.get('timestamps_s')))
            if face is not None:
                portrait = previs_short_face.portrait(out/'detail-face.npz',face,cameras,Ks,bodies)
                if weak_single_body:
                    actor = actors[0]
                    for key in ('short_face', 'schematic', 'quality', 'data'):
                        actor[key] = portrait[key]
                else:
                    actors.append(portrait)
                shot_result['detail_kind']='head'
                if shot_result.pop('limb_detail_pending',False):
                    shot_result['limitations'].remove('局部特写待校正')
                shot_result['limitations'].append('原片人脸已定位，画外姿态和身份待校正')
        weak_body = (len(actors)==1 and detail_kind is None and not omitted and not failures
                     and unsupported_detail_actor(actors[0],rows,observed_pose,source['height']))
        # A rejected whole-body run can still contain a measurable wrist. Require
        # the same source contour evidence as a crop with no body track at all.
        untracked_limb = (not actors and not shot_result.get('footwear_detail') and (
            (not rows and not tracks and not detail_review and detail_kind is None and not suppress_body_proxy)
            or (bool(omitted) and (detail_kind in {'hand','limbs'} or
                                   (detail_kind is None and not suppress_body_proxy)))))
        if (not hand_detail and not shot_result.get('detail_proxy') and not failures
                and not focus.get('suppressed_ids') and (weak_body or untracked_limb or
                     (not actors and not omitted and (detail_review or detail_kind in {'hand','limbs'})))):
            try:from . import previs_detail
            except ImportError:import previs_detail
            contour = previs_detail.visible_limb(folder/'input.mp4', depth, n, fps,
                                                  out/'visible-limb-contour.npz', cancel, untracked=untracked_limb)
            if contour:
                if weak_body:
                    shot_result['rejected_detail_body'] = dict(id=actors[0]['id'],
                        median_error_px=actors[0]['quality']['median_error_px'])
                    actors.clear()
                hand_detail = dict(observations=contour, identity_source='unknown',
                                   surface_depth=str(folder/'da3-raw.npz'))
                color = adjacent_detail_color(index,nodes,cast,palette,reactions,cast_report.get('color_aliases',{}))
                if color:
                    hand_detail.update(display_color_id=color,display_color_source='unique shared cast in adjacent shots')
                edits=confirmed_limb_edits(baseline,shot,result['source_sha256']) if retake else {}
                if 'side' not in edits:
                    prior=(baseline['shots'][:index] if retake and baseline.get('source_sha256')==result['source_sha256']
                           else result['shots'])
                    hand_detail.update(source_limb_side(folder/'input.mp4',contour,prior,shot,fps,out,cancel,reuse_direct=not retake))
                hand_detail.update(edits)
                shot_result.update(hand_detail=hand_detail,detail_kind='hand')
                if shot_result.pop('limb_detail_pending',False):
                    shot_result['limitations'].remove('局部特写待校正')
                shot_result['limitations'].append('原片掌腕和前臂已定位，人物身份待确认' if 'side' in hand_detail
                                                  else '原片掌腕和前臂已定位，人物身份和左右侧待确认')
        if not actors and not hand_detail and not failures and block_model:
            try:from . import previs_detail_forearm
            except ImportError:import previs_detail_forearm
            job = read_json(ROOT/'job.json',{})
            if previs_detail_forearm.eligible(shot_result,job,block_model,detail_kind,focus,suppress_body_proxy):
                insert = previs_detail_forearm.observe(folder/'input.mp4',n,fps,out/'visible-forearm.npz',
                                                        cancel,job.get('held_prop_mode','AUTO'))
                if insert:
                    hand_detail = dict(observations=insert['observations'],identity_source='unknown',prop_insert=insert)
                    if retake:
                        hand_detail.update(confirmed_limb_edits(baseline,shot,result['source_sha256']))
                    shot_result.update(hand_detail=hand_detail,detail_kind='hand')
                    if shot_result.pop('limb_detail_pending',False):
                        shot_result['limitations'].remove('局部特写待校正')
                    shot_result['limitations'].append('仅追踪连续入画的前臂与道具，左右侧及前后距离待确认')
        if detail_review and not actors and not shot_result.get('detail_proxy') and not hand_detail:
            shot_result.update(limb_detail_pending=True,detail_kind='unknown',detail_review=detail_review)
            shot_result['limitations'].append('人物框跨段不一致，人体待校正')
        if len(actors) > 1:
            try:
                from . import previs_layered_scale
            except ImportError:
                import previs_layered_scale
            previs_layered_scale.prepare(source['source'], shot_result, actors, folder, fps,
                                         (source['width'], source['height']), out, cancel)
        try:
            from . import previs_crowd_evidence
        except ImportError:
            import previs_crowd_evidence
        if str(shot['id']) in measured_groups:
            group = measured_groups[str(shot['id'])]
            crowd = None
            if group and group['persistent_faces'] >= max(6, len(actors)+2):
                crowd = dict(frame=group['frame'], source_faces=group['persistent_faces'],
                             generated_segments=len(actors), regions=group['regions'])
        else:
            crowd = previs_crowd_evidence.measure(source['source'], shot_result, fps, cancel)
        if crowd:
            shot_result['crowd_face_evidence'] = crowd
        if level is not None:shot_result['ground_z']=0.
        if summary.get('failures'):shot_result['limitations'].append('body generation failures')
        if not actors and not shot_result.get('hand_detail'):shot_result['limitations'].append('no reliable full-body track; camera only')
        if any(a.get('schematic') and not a.get('body_fallback') and not a.get('short_face') for a in actors):shot_result['limitations'].append('partial-person sweep is schematic; identity unresolved')
        if man.get('tracks'):
            if block_model=='REFERENCE' and not contact_groups and len(source['shots'])==1:
                try:from . import previs_occlusion_relink
                except ImportError:import previs_occlusion_relink
                previs_occlusion_relink.apply(shot_result,actors,folder,fps,man,out,cancel)
            shot_result['contact_groups'] = people_contact_groups.assign_actors(contact_groups, actors)
            analysis = read_json(folder/'people-identities.json', {})
            people_contact_groups.attach_visibility(out, man, shot_result, actors, fps, analysis)
            if man.get('pose_sampling'):
                evidence = people_pose_sampling.receipt(dict(source,source_sha256=result['source_sha256']),
                    shot,man,actors,rows,analysis,read_json(folder/'closeint-candidates.json',{}))
                atomic_json(out/'pose-observations.json',evidence)
                shot_result['pose_observations'] = str(out/'pose-observations.json')
        result['shots'].append(shot_result);atomic_json(ROOT/'previs.json',result)
        print(index+1,'actors',[(r['id'],r['quality']['median_error_px']) for r in actors],'camera',len(cameras),'scale',scale,flush=True)
    return result


