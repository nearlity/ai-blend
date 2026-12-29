"""Person discovery and serial recovery, supervised by the existing video worker."""
from pathlib import Path
import os
import time
import numpy as np
from storage import atomic_json, read_json, file_hash
import person_tracking as tracks
from diagnostic_performance import measured, Timeline

_CANCEL_ROOTS = set()


def tracker_options(native_features=True, fps=30):
    # Keep weak detections available to association, but require the original
    # 0.5 confidence to start a person. Lost identities survive short occlusions.
    return dict(tracker_type='botsort',track_high_thresh=.5,track_low_thresh=.1,
                new_track_thresh=.5,track_buffer=max(1,round(3*fps)),match_thresh=.8,fuse_score=True,
                gmc_method='sparseOptFlow',proximity_thresh=.1,appearance_thresh=.8,
                with_reid=native_features,model='auto')


def cancelled(directory):
    if any((Path(root)/n).exists() for root in {Path(directory), *_CANCEL_ROOTS}
           for n in ('cancel', 'cancel.request')):
        raise InterruptedError('已取消；已完成的人物结果已保留')


def _track_people(model, prepared, tracker_path, device, half, directory, width, height, count, progress, edits):
    import cv2
    history, thumbs, features = [], {}, {}
    results = model.track(str(prepared), stream=True, classes=[0], conf=.1,
                          tracker=str(tracker_path), device=device, half=half, verbose=False)
    for frame, result in enumerate(results):
        cancelled(directory)
        if edits is not None:
            edits.observe(frame, result.orig_img)
        rows = []
        if result.boxes.id is not None:
            rows = [{'id': int(i), 'box': b.tolist(), 'confidence':float(c)} for i,b,c in
                    zip(result.boxes.id.int().cpu().tolist(), result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().tolist())]
        for row in rows:
            ident = row['id']
            x1,y1,x2,y2 = np.asarray(row['box'], int)
            x1,x2 = np.clip((x1,x2), 0, width-1); y1,y2 = np.clip((y1,y2), 0, height-1)
            area = (x2-x1)*(y2-y1)
            if area > thumbs.get(ident, (0,''))[0]:
                path = directory/f'person-{ident}.jpg'
                crop = result.orig_img[y1:y2,x1:x2]
                if crop.size:
                    ok, encoded = cv2.imencode('.jpg', crop)
                    if ok:
                        encoded.tofile(str(path)); thumbs[ident] = (area, str(path))
        history.append(rows)
        for item in model.predictor.trackers[0].tracked_stracks:
            feature=getattr(item,'curr_feat',None)
            if feature is not None and item.score>=.6:
                bank=features.setdefault(str(item.track_id),[])
                if not bank or frame-bank[-1][0]>=10:
                    bank.append((frame,float(item.score),np.asarray(feature).tolist()))
                if len(bank)>32:bank.pop(min(range(len(bank)),key=lambda i:bank[i][1]))
        progress.emit('people_analyze', .05+.9*(frame+1)/max(1,count), f'分析人物 {frame+1}/{count}')
    if len(history) != count:
        raise ValueError('视频解码不完整，请换用普通 MP4 后重试')
    return history, thumbs, features


def _cpu_tracking_probe(model, prepared, count, directory):
    import cv2
    cap = cv2.VideoCapture(str(prepared))
    confirmed = []
    try:
        for frame in sorted({count//4, count//2, 3*count//4}):
            cancelled(directory)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok:
                continue
            result = model.predict(image, classes=[0], conf=.5, device='cpu', half=False, verbose=False)[0]
            if len(result.boxes):
                confirmed.append(frame+1)
    finally:
        cap.release()
    return confirmed


def analyze(job_path, video, character_fallback=False):
    directory = Path(job_path).parent
    job = read_json(job_path, {})
    source, _rig, start, end = video.validate_job(job)
    if source.suffix.lower() in video.IMAGE_EXTENSIONS:
        raise ValueError('多人识别请选择视频')
    if job.get('check_runtime'):
        video.check_generation_runtime(job_path, hands=False)
    video.configure_environment()
    import cv2
    from ultralytics import YOLO
    prepared = directory/'people-input.mp4'
    progress = video.Progress(directory)
    progress.emit('prepare', .01, '准备分析视频')
    with measured(directory, '人物视频转码'):
        timing = video.prepare_video(source, prepared, start, end, record_source_frames=True)
    timeline = Timeline(directory)
    cap = cv2.VideoCapture(str(prepared))
    count, width, height = [int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
    tracking_fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    cap.release()
    checkpoint = video.runtime_root()/'models/checkpoints/yolo/yolov8x.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError('缺少人物检测模型，请在设置中连接完整视频 AI 资源')
    model = YOLO(str(checkpoint))
    from ultralytics.nn.modules.head import Detect
    head=model.model.model[-1]
    native_features=isinstance(head,Detect) and not getattr(head,'end2end',False)
    # Never let auto ReID fetch a fallback classifier behind the user's back.
    tracker=tracker_options(native_features, tracking_fps)
    tracker_path=directory/'people-tracker.yaml'
    atomic_json(tracker_path,tracker)  # JSON is a YAML subset.
    device = 0 if job.get('device', 'cuda') == 'cuda' else 'cpu'
    if device == 0:
        import torch
        from compute_devices import require_cuda
        require_cuda(torch.cuda)
    from people_edits import CameraEdits, reconcile as reconcile_edits
    edits = None if character_fallback else CameraEdits()
    timeline.lap('人物检测初始化')
    history, thumbs, features = _track_people(model, prepared, tracker_path, device, device==0,
                                               directory, width, height, count, progress, edits)
    retry = None
    if character_fallback and device == 0 and count >= 15 and not any(history):
        with measured(directory, '空人物镜头复查'):
            retry_model = YOLO(str(checkpoint))
            confirmed = _cpu_tracking_probe(retry_model, prepared, count, directory)
            retry = dict(cpu_confirmed_frames=confirmed, tracked_frames=0)
            if len(confirmed) >= 2:
                # A separate model has a new predictor and freshly initialized track IDs.
                recovered_history, recovered_thumbs, recovered_features = _track_people(
                    retry_model, prepared, tracker_path, 'cpu', False, directory,
                    width, height, count, progress, None)
                retry['tracked_frames'] = sum(bool(row) for row in recovered_history)
                if retry['tracked_frames']:
                    history, thumbs, features = recovered_history, recovered_thumbs, recovered_features
            del retry_model
        atomic_json(directory/'people-tracking-retry.json', retry)
    timeline.lap('人物检测和跟踪')
    pose_recovery = {}
    if character_fallback:
        from people_pose_recovery import recover as recover_missed_regions
        with measured(directory, '漏检人物姿态补查'):
            pose_recovery = recover_missed_regions(prepared, history, model, device, video.runtime_root(),
                lambda: cancelled(directory), semantic=job.get('world_cast'))
    import person_crossing
    crossing_repairs = person_crossing.repair(history, prepared, lambda: cancelled(directory))
    if crossing_repairs:
        signatures = person_crossing.relabel_samples(features, history)
        person_crossing.refresh_thumbnails(directory, prepared, history, crossing_repairs, thumbs)
    else:
        signatures = {key:[row[2] for row in bank] for key,bank in features.items()}
    people,identity_report = tracks.reconcile_tracks(history, width, height, signatures, fps=tracking_fps)
    identity_report['crossing_repairs'] = crossing_repairs
    if retry is not None:
        identity_report['tracking_retry'] = retry
    if pose_recovery:
        identity_report['pose_recovery'] = pose_recovery
    if character_fallback and len(people)==1:
        from previs_visibility import retain_short
        people,short=retain_short(people,history,width,height,prepared,lambda:cancelled(directory))
        if short:identity_report['short_secondary']=short
    import person_identity
    identity_root=person_identity.locate()
    cuts = edits.cuts if edits is not None else []
    evidence = {}
    if identity_root is not None and len(people)>1:
        opening=person_identity.opening_fragment(people,history,width,height) if character_fallback else None
        candidates=people+[opening] if opening else people
        with measured(directory, '人物外观特征'):
            evidence=person_identity.extract(prepared,history,candidates,identity_root,
                lambda:cancelled(directory),lambda value,message:progress.emit('people_identity',.95+.03*value,message))
        people,reid_report=person_identity.reconnect(people,evidence,history,width,height,fps=tracking_fps,cuts=cuts)
        if opening and len(people)>1:
            people,repair=person_identity.restore_opening(people,opening,evidence)
            if repair:reid_report['opening_fragment']=repair
        atomic_json(directory/'people-appearance.json',dict(evidence=evidence,**reid_report))
        identity_report['appearance']=reid_report
    else:
        identity_report['appearance']=dict(state='not_installed' if identity_root is None else 'not_needed')
    if cuts:
        people,joins=reconcile_edits(people,evidence,cuts,count,30,width,height)
        identity_report['edits']=dict(frames=cuts,joins=joins)
    if character_fallback:
        # Preserve measured partial bodies before the pose solver decides which
        # joints can be articulated. A standing co-actor does not veto recovery.
        mask_cast = []
        if job.get('fast_mode'):
            for person in people:
                runs = person['runs']
                if len(runs)<2:
                    continue
                early, later = runs[:2]
                # A short detection preceding a long same-track run warrants a
                # local continuity check even without a semantic model.
                if (early['first']>=30 and 6<=early['end']-early['first']<=24
                        and 6<=later['first']-early['end']<=60 and later['end']-later['first']>=45):
                    mask_cast.append(person)
        elif job.get('world_cast') and any('lying' in str(v).lower() or 'fall' in str(v).lower()
                for v in (job['world_cast'].get('entities',[]),job['world_cast'].get('temporal_observations',[]))):
            mask_cast = people
        if mask_cast:
            import people_mask_recovery
            with measured(directory, 'SAM2 人物续接'):
                identity_report['mask_recovery']=people_mask_recovery.supplement(
                    prepared,mask_cast,history,lambda:cancelled(directory),runtime=video.runtime_root())
        import anthro_tracking
        people, role_evidence = anthro_tracking.resolve(
            prepared, source, people, count, width, height, model, device, video.runtime_root(),
            job.get('previous_anthropomorphic', False), lambda: cancelled(directory))
        atomic_json(directory/'people-role-evidence.json', role_evidence)
        if not role_evidence.get('suppress_body_proxy'):
            source_cap=cv2.VideoCapture(str(source))
            native_fps=source_cap.get(cv2.CAP_PROP_FPS) or 30
            source_cap.release()
            if people:
                import people_dark_gaps
                extra = people_dark_gaps.supplement(prepared, people, history, model, device,
                    video.runtime_root(), lambda: cancelled(directory), native_fps)
                if extra:
                    identity_report['low_light_gaps'] = extra
                if not any(person.get('role_type') for person in people):
                    import people_edge_observations
                    edges = people_edge_observations.supplement(prepared,people,history,model,device,width,height,
                                                               lambda:cancelled(directory),native_fps)
                    if edges:identity_report['source_edge_detections'] = edges
            else:
                import people_low_light
                people, low_light_history, evidence = people_low_light.recover(
                    prepared, history, model, device, video.runtime_root(), lambda: cancelled(directory),native_fps)
                if evidence:
                    identity_report['low_light'] = evidence
                if not people and abs(native_fps-30.) < .03:
                    import people_dark_source_seed
                    people,source_history,source_evidence=people_dark_source_seed.recover(
                        prepared,history,model,device,video.runtime_root(),lambda:cancelled(directory),
                        native_fps,pixels=source,offset=round(start*native_fps))
                    if source_evidence:
                        identity_report['low_light_native_seeds']=source_evidence
                    if people:
                        low_light_history=source_history
                if people:
                    history = low_light_history
                    thumbs = {}
                    signatures = {}
        if not job.get('person_hints') and not role_evidence.get('suppress_body_proxy'):
            from people_contact_identity import reconnect as reconnect_visible_partner
            people,contact = reconnect_visible_partner(prepared,people,count,width,height,
                                                       lambda:cancelled(directory),directory)
            if contact:
                identity_report['contact_continuity'] = contact
        if job.get('person_hints'):
            import people_region_hint
            evidence = people_region_hint.apply(prepared,job['person_hints'],people,history,
                                                video.runtime_root(),lambda:cancelled(directory))
            atomic_json(directory/'person-region-review.json',evidence)
            if not any(r['status']=='confirmed' for r in evidence):
                raise ValueError('局部人物提示未找到可补充的连续面部观测，保留当前预演')
    if character_fallback and job.get('travelling_cast') and not cuts and not job.get('person_hints'):
        from previs_tracking_travel import recover_fragments
        fragments = recover_fragments(prepared,people,history,width,height,30,lambda: cancelled(directory))
        if fragments:
            identity_report['travel_fragments'] = fragments
        # Re-ID rebuilds runs with a minimum length. Add a cut-short
        # companion only after that pass, while IDs are still native.
        if (len(people)>=2 and not any(p.get('role_type') for p in people)
                and not identity_report.get('short_secondary')):
            from previs_visibility import retain_short
            people,short=retain_short(people,history,width,height,prepared,lambda:cancelled(directory))
            if short:identity_report['short_companion']=short
    if (character_fallback and not cuts and not job.get('fast_mode') and not job.get('person_hints')
            and job.get('block_model')=='REFERENCE' and job.get('motion_profile')=='SIMPLIFIED'
            and job.get('people_focus')=='ALL' and not job.get('preserve_existing_cast')
            and not any(job.get('cast_signature',())) and not role_evidence.get('suppress_body_proxy')):
        if job.get('court_witness'):
            from people_short_tracks import recover as recover_short_tracks
            with measured(directory, '短镜头场上人物补查'):
                short_court = recover_short_tracks(prepared, people, history, width, height, model, device,
                                                   job, lambda: cancelled(directory),
                                                   clock=timing.get('decoded_source_frames'))
            if short_court:
                identity_report['short_court'] = short_court
        from previs_subject_continuity import supplement as reobserve_subjects
        with measured(directory, '多人遮挡复查'):
            continuity = reobserve_subjects(prepared, people, history, width, height, model, device,
                                            video.runtime_root(), timing.get('decoded_source_frames'),
                                            lambda: cancelled(directory))
        if continuity:
            identity_report['subject_continuity'] = continuity
        from previs_interaction_pair import retain_opening
        pair_opening = retain_opening(people, history, width, height, tracking_fps)
        if pair_opening:
            identity_report['pair_opening'] = pair_opening
        from people_crowd import supplement as recover_crowd
        crowd = recover_crowd(people, history, width, height, tracking_fps, prepared, lambda: cancelled(directory))
        if crowd:
            identity_report['crowd_pan'] = crowd
    # Public numbering belongs to the final cast, not transient detector IDs.
    # Keep native IDs separately so evidence remains traceable after relabeling.
    identity_report['public_ids']={}
    ordered = sorted(people, key=lambda p: (bool(p.get('dark_gap_confirmed')), p['first'], int(p['id'])))
    for index,person in enumerate(ordered,1):
        native=person['id'];person['source_ids']=person.get('source_ids',[native])
        person['thumbnail']=thumbs.get(int(native),(0,''))[1]
        person['id']=str(index);identity_report['public_ids'][str(index)]=person['source_ids']
    if (character_fallback and not cuts and not job.get('fast_mode') and not job.get('person_hints')
            and job.get('include_blockout',True) and job.get('held_prop_mode')=='AUTO'
            and job.get('block_model')=='REFERENCE' and job.get('motion_profile')=='SIMPLIFIED'
            and job.get('people_focus')=='ALL' and not job.get('preserve_existing_cast')
            and not any(job.get('cast_signature',()))):
        from people_flag_prefix import recover as recover_carrier
        carrier=recover_carrier(prepared,people,count,width,height,tracking_fps,model,device,
                                lambda:cancelled(directory))
        if carrier:
            identity_report['carrier_prefix']=carrier
    if character_fallback and job.get('fast_mode'):
        identity_report['source_pose']=dict(state='fast_mode',model='rtmpose')
    elif character_fallback:
        import gc
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        from people_source_pose import collect as collect_source_pose, confirmed_reflections
        from people_pose_sampling import mode as sampling_mode
        with measured(directory, 'ViTPose 全帧采集' if sampling_mode(job)=='FULL' else 'ViTPose 原片采集'):
            identity_report['source_pose']=collect_source_pose(
                prepared,people,video.runtime_root(),lambda:cancelled(directory),history=history,
                policy=sampling_mode(job),clock=timing.get('decoded_source_frames'))
        if identity_report['source_pose'].get('state')=='measured' and not job.get('person_hints'):
            reflections=confirmed_reflections(prepared,people,timing.get('decoded_source_frames',[]),
                                              lambda:cancelled(directory))
            if reflections:
                identity_report['suppressed_reflections']=reflections
                people=[person for person in people if person['id'] not in reflections]
    atomic_json(directory/'people-detections.json',history)
    atomic_json(directory/'people-identities.json',dict(signatures=signatures,**identity_report))
    if not people:
        raise ValueError('未找到持续可见的人物，请使用全身清晰的视频')
    manifest = dict(schema=tracks.SCHEMA, source=str(source), source_sha256=file_hash(source),
                    start_seconds=start, end_seconds=end, prepared=str(prepared), prepared_sha256=file_hash(prepared),
                    fps=30, frames=count, width=width, height=height, tracks=people,
                    tracking=dict(policy=person_crossing.TRACKING_POLICY,detector_confidence=.1,**tracker))
    decoded_frames = timing.get('decoded_source_frames', [])
    if len(decoded_frames) == count:
        manifest['decoded_source_frames'] = decoded_frames
    if cuts:
        manifest['cut_frames']=cuts
    if character_fallback:
        from people_contact_groups import analyze as contact_groups
        from people_pose_sampling import mode as sampling_mode, POLICY
        manifest['pose_sampling'] = dict(mode=sampling_mode(job), algorithm=POLICY, body_clock='continuous_30hz',
                                         model_sha256=identity_report.get('source_pose',{}).get('model_sha256'),
                                         decoded_clock_sha256=video.cache_key(decoded_frames))
        manifest['contact_groups'] = contact_groups(manifest)
        if manifest['contact_groups'] and not job.get('fast_mode'):
            from people_group_masks import prepare as prepare_contact_masks
            from people_group_observations import rebuild as rebuild_contact_poses
            with measured(directory, '分人物掩膜与姿态'):
                try:
                    manifest = prepare_contact_masks(manifest, directory, video.runtime_root(),
                                                     lambda:cancelled(directory))
                    for person in manifest['tracks']:
                        if mask := person.get('contact_mask'):
                            mask.setdefault('sha256', file_hash(mask['path']))
                    source_review = rebuild_contact_poses(manifest, directory, video.runtime_root(),
                                                          lambda:cancelled(directory))
                except InterruptedError:
                    raise
                except (OSError, ValueError, RuntimeError) as error:
                    source_review = dict(state='reverted', reason=str(error))
            identity_report['contact_pose_rebuild'] = source_review
            identity_report['contact_mask_review'] = manifest.get('contact_mask_review')
            atomic_json(directory/'people-identities.json',dict(signatures=signatures,**identity_report))
    if character_fallback and manifest.get('pose_sampling'):
        from people_wrist_fragments import retain
        manifest = retain(manifest, history, job)
        people = manifest['tracks']
    # Review labels must reflect exactly the final selectable identities,
    # including removal of very short detections that never became a track.
    with measured(directory, '人物复核视频'):
        write_review(manifest,directory,video)
    tracks.validate_manifest(manifest)
    manifest_path = directory/'people.json'
    atomic_json(manifest_path, manifest)
    result = dict(ok=True,state='completed',message=f'找到 {len(people)} 个人物，请勾选',
                  people_manifest=str(manifest_path))
    atomic_json(directory/'result.json', result)
    atomic_json(directory/'progress.json', dict(result,progress=1))
    return result


def _small_device(job, task_count):
    """Use the actual CUDA mask, never a GPU name or fluctuating free memory."""
    if task_count < 2 or job.get('device', 'cuda') != 'cuda':
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        return 0 < total <= 6 * 1024**3
    except (ImportError, OSError, RuntimeError, AttributeError, AssertionError, TypeError, ValueError):
        # Normal inference owns device diagnostics.
        return False


def _release_between_runs():
    import gc
    import sys
    gc.collect()
    torch = sys.modules.get('torch')
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except (AttributeError, RuntimeError, OSError):
            # A damaged CUDA context should not replace the saved run status.
            pass


def recover(job_path, video, *, previs_attempt=None):
    directory = Path(job_path).parent
    job = read_json(job_path, {})
    manifest_path = Path(job['people_manifest'])
    manifest = tracks.validate_manifest(read_json(manifest_path, {}))
    # The ordinary backend consumes 30 Hz tracks. Interaction recovery owns
    # native-rate manifests and must not enter this fixed-rate path.
    if manifest['fps'] != 30:
        raise ValueError('人物分析帧率不匹配，请重新解析视频')
    if file_hash(manifest_path) != job['people_manifest_sha256']:
        raise ValueError('人物分析已变化，请重新选择人物')
    if file_hash(manifest['prepared']) != manifest['prepared_sha256'] or file_hash(job['input']) != manifest['source_sha256']:
        raise ValueError('视频已变化，请重新分析人物')
    selected = set(job['people_ids'])
    if not selected or selected-set(t['id'] for t in manifest['tracks']):
        raise ValueError('请勾选有效人物')
    tasks = [(p, i, run) for p in manifest['tracks'] if p['id'] in selected for i,run in enumerate(p['runs'])]
    summary = dict(schema=tracks.SCHEMA, source=manifest['source'], start_seconds=manifest['start_seconds'],
                   manifest=str(manifest_path), fps=30, frames=manifest['frames'], results=[], failures=[])
    if previs_attempt == 'initial':
        # Identify the writer even if a native predictor exits between two people.
        summary.update(manifest_hash=job['people_manifest_sha256'], attempt_pid=os.getpid())
        atomic_json(directory/'people-result.json', summary)
    pending = {}
    if previs_attempt == 'retry':
        # Retry only failed runs in a fresh worker. Keep the original evidence
        # and the exact paths of successful 3D observations.
        summary = read_json(directory/'people-first-attempt.json', {})
        if summary.get('manifest_hash') != job['people_manifest_sha256'] or 'completion' in summary:
            raise ValueError('人物记录已变化，无法复用首次生成的片段')
        pending = {(f['person_id'], f['run']):f for f in summary['failures']}
        task_order = {(p['id'],i):index for index,(p,i,_) in enumerate(tasks)}
        tasks = [(p,i,r) for p,i,r in tasks if pending.get((p['id'],i), {}).get('retryable')]
    small_device = _small_device(job, len(tasks))
    if small_device:
        summary['limited_batch'] = 1
    progress = video.Progress(directory)
    progress_type = video.Progress
    for task_index, (person, run_index, run) in enumerate(tasks):
        cancelled(directory)
        label = f"人物 {person['id']} · {run_index+1}/{len(person['runs'])}"
        folder = directory/f"person-{person['id']}-{run_index+1}"
        if previs_attempt == 'retry':
            folder = directory/'body-retry'/folder.name
        folder.mkdir(parents=True,exist_ok=True)
        payload = dict(job, input=manifest['prepared'], start_seconds=run['first']/30, end_seconds=run['end']/30,
                       check_runtime=False, detect_hands=False, compatibility_glb=False,
                       selected_person={'id':person['id'], 'boxes':run['boxes'],
                                        'width':manifest['width'], 'height':manifest['height']})
        if run.get('crowd_pan'):
            payload['selected_person']['crowd_pan'] = True
        if person.get('role_type') in {'anthropomorphic', 'low_light_human'}:
            payload['selected_person'].update(role_type=person['role_type'],
                pose_observations=person['pose_observations'], pose_first=run['first'])
        if person.get('pose_source') == 'vitpose_h_full_frame':
            payload['selected_person'].update(pose_source=person['pose_source'],
                pose_observations=person['pose_observations'],pose_first=run['first'])
            if manifest.get('pose_sampling'):
                payload['selected_person']['pose_sampling'] = manifest['pose_sampling']
        payload.pop('people_operation', None)
        unmasked = payload['selected_person'].copy()
        from people_group_observations import MaskInputError, body_payload
        try:
            contact_metadata = body_payload(manifest, person, run) if previs_attempt is not None else None
        except (OSError, ValueError, KeyError):
            contact_metadata = None
        if contact_metadata:
            payload['selected_person']['boxes'] = contact_metadata.pop('boxes')
            payload['selected_person']['contact_input'] = contact_metadata
        if small_device or previs_attempt == 'retry':
            payload['feature_batch_size'] = 1
        atomic_json(folder/'job.json',payload)
        class PersonProgress(progress_type):
            def emit(self, stage, value, message):
                event = super().emit(stage,value,message)
                progress.emit('people_generate',(task_index+max(0,min(.99,value)))/len(tasks),label+' · 生成中')
                cancelled(directory)
                return event
        video.Progress = PersonProgress
        try:
            try:
                result = video.run(folder/'job.json')
            except MaskInputError as error:
                if not contact_metadata:
                    raise
                payload['selected_person'] = unmasked
                if person.get('pose_observations'):
                    payload['selected_person'].pop('pose_observations', None)
                    payload['selected_person'].pop('pose_source', None)
                atomic_json(folder/'job.json',payload)
                result = video.run(folder/'job.json')
                result['contact_input_fallback'] = str(error)
            if previs_attempt is None:
                import people_occlusion
                held = people_occlusion.occluded_tail(person, run, manifest['tracks'], manifest['fps'])
                if held is not None:
                    result = people_occlusion.protect_motion(result, held, manifest['fps'], folder)
                    atomic_json(folder/'result.json', result)
            summary['results'].append(dict(result, person_id=person['id'], run=run_index,
                                           first=run['first'], end=run['end']))
            pending.pop((person['id'],run_index), None)
        except InterruptedError:
            raise
        except Exception as exc:
            from compute_devices import runtime_issue
            issue = runtime_issue(exc)
            failure = dict(person_id=person['id'], run=run_index, message=str(exc))
            if isinstance(getattr(exc, 'diagnostic', None), dict):
                failure['diagnostic'] = exc.diagnostic
            if issue:
                failure['device_issue'] = issue
            if previs_attempt:
                failure.update(first=run['first'], end=run['end'], error_type=type(exc).__name__)
                permanent = isinstance(exc, (FileNotFoundError, PermissionError, ImportError)) or getattr(exc, 'errno', None) == 28
                # A missing CUDA DLL can fail 3D inference while the independent
                # CPU pose provider and the source frames are still usable.
                failure['fallback_allowed'] = not permanent or bool(issue)
                failure['retryable'] = not permanent and (not issue or issue['code'] == 'cuda_out_of_memory')
            if previs_attempt == 'retry':
                pending[(person['id'],run_index)] = failure
            else:
                summary['failures'].append(failure)
        finally:
            video.Progress = progress_type
            if previs_attempt == 'retry':
                summary['failures'] = list(pending.values())
            atomic_json(directory/'people-result.json',summary)
            if task_index+1 < len(tasks):
                _release_between_runs()
    if previs_attempt == 'initial' and summary['failures']:
        atomic_json(directory/'people-first-attempt.json',summary)
    if previs_attempt == 'retry':
        summary['results'].sort(key=lambda row: task_order[(row['person_id'],row['run'])])
        atomic_json(directory/'people-result.json',summary)
    count = len(summary['results'])
    people_count=len({row['person_id'] for row in summary['results']})
    message = f"已生成 {people_count} 个人物" + (f"，{len(summary['failures'])} 段失败，可重试" if summary['failures'] else '')
    if count and not (previs_attempt and summary['failures']):
        from completion_worker import complete_generated
        progress.emit('people_complete', .99, '衔接动作空档')
        summary, completion_message = complete_generated(summary, manifest, directory, lambda: cancelled(directory))
        cancelled(directory)
        atomic_json(directory/'people-result.json', summary)
        if completion_message:
            message += '；' + completion_message
    result = dict(ok=bool(count),state='completed' if count else 'failed',message=message,
                  people_result=str(directory/'people-result.json'))
    if not count and summary['failures']:
        first=summary['failures'][0]
        result['message'] = first.get('device_issue',{}).get('message') or first['message']
    if summary['failures'] and not previs_attempt:
        from compute_devices import record_device_issue
        device_issue=next((f['device_issue'] for f in summary['failures'] if f.get('device_issue')),None)
        if device_issue:
            record_device_issue(directory,device_issue)
            result['device_issue']=device_issue
            if device_issue['message'] not in result['message']:
                result['message']+=' · '+device_issue['message']
    atomic_json(directory/'result.json',result)
    atomic_json(directory/'progress.json',dict(result,progress=1 if count else 0))
    return result


def merge(job_path,video):
    """A derived analysis leaves the original task and existing scene data intact."""
    folder=Path(job_path).parent;job=read_json(job_path,{})
    source=Path(job['people_manifest']);original=tracks.validate_manifest(read_json(source,{}))
    if (file_hash(source)!=job['people_manifest_sha256']
            or file_hash(original['prepared'])!=original['prepared_sha256']
            or file_hash(job['input'])!=original['source_sha256']):
        raise ValueError('人物分析或视频已变化，请重新分析')
    manifest=tracks.merge_tracks(original,job['merge_source'],job['merge_target'])
    if 'focus' in manifest:
        from people_focus import select_tracks
        manifest['focus']=select_tracks(manifest)
    manifest['derived_from']=str(source)
    write_review(manifest,folder,video)
    atomic_json(folder/'people.json',manifest)
    result=dict(ok=True,state='completed',message='编号已合并，请生成动作',people_manifest=str(folder/'people.json'))
    atomic_json(folder/'result.json',result);return result


def write_review(manifest,folder,video):
    import cv2
    import imageio_ffmpeg
    import subprocess
    folder=Path(folder)
    frames=[[] for _ in range(manifest['frames'])]
    for person in manifest['tracks']:
        for run in person['runs']:
            for i,box in enumerate(run['boxes']):frames[run['first']+i].append((person['id'],box))
    # Select portraits from the corrected identity, not the reused native ID.
    # Prefer a separated body over the larger box around two hugging people.
    portraits={}
    for index,rows in enumerate(frames):
        for identity,box in rows:
            p=np.asarray(box);area=float((p[2:]-p[:2]).prod());overlap=0.
            for other,q in rows:
                if other==identity:continue
                q=np.asarray(q)
                intersection=np.maximum(0,np.minimum(p[2:],q[2:])-np.maximum(p[:2],q[:2])).prod()
                overlap=max(overlap,intersection/max(1,min(area,(q[2:]-q[:2]).prod())))
            score=(len(rows),area*(1-overlap)**2)
            if score>portraits.get(identity,((-1,-1),None))[0]:portraits[identity]=(score,index)
    # A confirmed partial silhouette can be reviewed under the matching ID. Its
    # cropped rectangle is not a complete body crop or a replacement portrait.
    for person in manifest['tracks']:
        for edge in person.get('edge_observations', []):
            for hit in edge['detections']:
                rows=frames[hit['frame']]
                if not any(ident==person['id'] for ident,_ in rows):
                    rows.append((person['id'],hit['box']))
    raw=folder/'people-review-raw.mp4';review=folder/'people-review.mp4'
    cap=cv2.VideoCapture(manifest['prepared'])
    writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),manifest['fps'],(manifest['width'],manifest['height']))
    if not writer.isOpened():cap.release();raise RuntimeError('无法写入人物预览视频')
    try:
        progress=video.Progress(folder)
        for index,rows in enumerate(frames):
            cancelled(folder);ok,image=cap.read()
            if not ok:raise ValueError('视频解码不完整，请重新分析')
            for identity,box in rows:
                if portraits[identity][1]!=index:continue
                x1,y1,x2,y2=np.asarray(box,int)
                crop=image[max(0,y1):min(manifest['height'],y2),max(0,x1):min(manifest['width'],x2)]
                if crop.size:
                    ok,encoded=cv2.imencode('.jpg',crop)
                    if ok:
                        path=folder/f'person-{identity}.jpg';encoded.tofile(str(path))
                        person=next(p for p in manifest['tracks'] if p['id']==identity)
                        person['thumbnail']=str(path);person['thumbnail_frame']=index
            for identity,box in rows:
                ident=int(identity);x1,y1,x2,y2=np.asarray(box,int)
                color=((ident*67)%180+60,(ident*113)%180+60,(ident*37)%180+60)
                cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
                cv2.putText(image,'P'+identity,(x1,max(20,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
            writer.write(image)
            progress.emit('people_merge',(index+1)/len(frames),'更新人物编号')
    finally:cap.release();writer.release()
    cancelled(folder)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-i',str(raw),
                    '-an','-c:v','libx264','-pix_fmt','yuv420p',str(review)],check=True,
                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    cancelled(folder);raw.unlink(missing_ok=True)
    manifest['review']=str(review)


def analyze_auto(job_path, video):
    """Publish one final manifest after discovery and optional pair tracking.

    Each candidate keeps its own preparation, FPS, review and identity files.
    Incomplete candidates never replace the previous scene's analysis.
    """
    import gc
    import interaction_runtime
    from people_routing import choose
    directory = Path(job_path).parent
    job = read_json(job_path, {})
    progress = video.Progress(directory)
    progress_type = video.Progress
    _CANCEL_ROOTS.add(directory)
    class DiscoveryProgress(progress_type):
        def emit(self, stage, value, message):
            cancelled(directory)
            return progress.emit(stage, min(.96, value * .5), message)
    try:
        standard = directory/'standard-analysis'
        standard.mkdir(exist_ok=True)
        atomic_json(standard/'job.json', dict(job, people_backend='STANDARD'))
        video.Progress = DiscoveryProgress
        analyze(standard/'job.json', video)
        manifest = tracks.validate_manifest(read_json(standard/'people.json', {}))
        route = choose(manifest, interaction_runtime.available(), job.get('device', 'cuda'))
        route['discovery_manifest'] = str(standard/'people.json')
        route['discovery_sha256'] = file_hash(standard/'people.json')
        if route['backend'] == 'INTERACTION':
            gc.collect()
            import torch
            torch.cuda.empty_cache()
            from interaction_worker import run as interaction
            pair = directory/'pair-analysis'; pair.mkdir(exist_ok=True)
            atomic_json(pair/'job.json', dict(job, people_backend='INTERACTION', check_runtime=False))
            class PairProgress(progress_type):
                def emit(self, stage, value, message):
                    cancelled(directory)
                    return progress.emit(stage, .5 + min(.48, value * .48), message)
            video.Progress = PairProgress
            try:
                interaction(pair/'job.json', video)
                candidate = tracks.validate_manifest(read_json(pair/'people.json', {}))
                if candidate['source_sha256'] != manifest['source_sha256']:
                    raise ValueError('视频已变化，请重新分析人物')
                manifest = candidate
            except (ValueError, FileNotFoundError) as error:
                # Only documented pair prerequisites may fall back. Decode,
                # integrity and inference failures must remain visible errors.
                expected = ('双人互动需从两人清晰分开的画面开始', '人物长时间完全离开画面',
                            '双人互动需要至少 16 帧', '请先安装双人互动资源', '双人互动资源损坏',
                            '双人互动资源清单不匹配')
                if not any(str(error).startswith(prefix) for prefix in expected):
                    raise
                route.update(backend='STANDARD', reason='pair_prerequisite_failed', detail=str(error))
        cancelled(directory)
        from people_focus import select_tracks
        manifest['focus']=select_tracks(manifest)
        manifest['routing'] = route
        atomic_json(directory/'routing.json', route)
        atomic_json(directory/'people.json', manifest)
        result = dict(ok=True, state='completed', message=f"找到 {len(manifest['tracks'])} 个人物",
                      people_manifest=str(directory/'people.json'))
        if manifest['focus']['suppressed_ids']:
            result['message']+=f" · 已勾选 {len(manifest['focus']['selected_ids'])} 个主要人物"
        atomic_json(directory/'result.json', result)
        atomic_json(directory/'progress.json', dict(result, progress=1))
        return result
    finally:
        video.Progress = progress_type
        _CANCEL_ROOTS.discard(directory)


def run(job_path, video):
    job=read_json(job_path,{})
    operation=job.get('people_operation')
    if operation == 'recover':
        from people_routing import backend_for
        path = Path(job['people_manifest'])
        if file_hash(path) != job['people_manifest_sha256']:
            raise ValueError('人物分析已变化，请重新选择人物')
        backend = backend_for(tracks.validate_manifest(read_json(path, {})))
    else:
        backend = job.get('people_backend', 'AUTO')
    if backend=='INTERACTION' and operation!='merge':
        from interaction_worker import run as interaction
        return interaction(job_path,video)
    if operation=='merge':return merge(job_path,video)
    if operation == 'analyze':
        if backend == 'AUTO':return analyze_auto(job_path, video)
        return analyze(job_path, video)
    return recover(job_path, video)
