"""Serial, cancellable shot/camera/actor pipeline. No cross-cut body inference."""
from pathlib import Path
import sys,os,time,argparse,subprocess,traceback,shutil,json
from storage import read_json,atomic_json,file_hash
from compute_devices import record_device_issue
from diagnostic_performance import measured


def _insert_status(shots):
    """Distinguish valid limb observations from empty full-body results."""
    empty, inserts = [], []
    for shot in shots:
        if shot.get('actors') or (shot.get('footwear_detail') and Path(shot['footwear_detail']).is_file()):
            continue
        if shot.get('local_motion'):
            if any(t.get('kind')=='block' for t in shot['local_motion']['tracks']):
                inserts.append(str(shot['id']))
            continue
        hand = shot.get('hand_detail') or {}
        source = hand.get('observations')
        if source and Path(source).is_file():
            inserts.append(str(shot['id']))
        else:
            empty.append(str(shot['id']))
    return empty, inserts


def cancel(folder):
    if any((Path(folder)/name).exists() for name in ('cancel','cancel.request')):raise InterruptedError('已取消镜头预演；原始结果保留')


def child(command,folder,root,stage='处理', *, progress_span=None):
    with measured(folder,stage):
        return _run_child(command,folder,root,stage,progress_span)


class NativeProcessExit(RuntimeError):
    """A child stopped before it could return a Python failure record."""

    def __init__(self, message, returncode=None):
        super().__init__(message)
        self.returncode = returncode


def _run_child(command,folder,root,stage,progress_span=None):
    error_file=folder/'step-error.json'
    error_file.unlink(missing_ok=True)
    log_path=folder/'process.log'
    with log_path.open('ab') as log:
        start=log.tell()
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        atomic_json(folder/'process.json',dict(pid=process.pid,command=command))
        try:
            published = None
            while process.poll() is None:
                cancel(root)
                if progress_span is not None and folder != root:
                    status = read_json(folder/'progress.json', {}) or {}
                    message = status.get('message')
                    value = status.get('progress')
                    if status.get('state') not in ('failed', 'completed', 'cancelled') and message != published and message:
                        low, high = progress_span
                        fraction = max(0., min(.99, float(value))) if isinstance(value, (int, float)) else 0.
                        parent = read_json(root/'progress.json', {}) or {}
                        current = max(parent.get('progress', 0.) or 0., low+fraction*(high-low))
                        atomic_json(root/'progress.json', dict(state='running', progress=current,
                            shot_index=int(folder.name.split('-')[-1]),
                            message=f"镜头 {int(folder.name.split('-')[-1])} · {message}"))
                        published = message
                time.sleep(.2)
            if process.returncode:
                # Each invocation owns this record. Never show an earlier
                # person's successful result or an old failure on retry.
                detail=read_json(error_file,{}).get('message','')
                from compute_devices import runtime_issue
                issue=runtime_issue(detail)
                if not detail or 'returned non-zero exit status' in detail:
                    with log_path.open('rb') as stream:
                        stream.seek(max(start,log_path.stat().st_size-65536))
                        issue=issue or runtime_issue(stream.read().decode('utf8','replace'))
                if issue:
                    detail=issue['message']
                    record_device_issue(root,issue)
                elif 'Command ' in detail and 'returned non-zero exit status' in detail:
                    detail=detail.partition('Command ')[0]+'辅助进程异常退出，详见任务记录'
                reason=' '.join(detail.split())[:120] or f'进程退出码 {process.returncode}，详见任务记录'
                shot=(folder.name.removeprefix('shot-').lstrip('0') if folder!=root
                      else read_json(root/'progress.json',{}).get('shot_index'))
                prefix=f'镜头 {shot} · ' if shot else ''
                message=f'{prefix}{stage}失败 · {reason}'
                # 3 can also mean a normal command failure. Only an unreported
                # body-worker exit is eligible, and the caller must still prove
                # ownership of a partial checkpoint before starting a retry.
                code = process.returncode & 0xffffffff
                body_step = (len(command) >= 2 and command[-2] == '--step'
                             and command[-1] in ('body', 'retry-body'))
                unexplained = (code == 3 and body_step and not error_file.exists()
                               and (not issue or issue.get('code') == 'cuda_out_of_memory'))
                if code == 0xc0000005 or unexplained:
                    raise NativeProcessExit(message, process.returncode)
                raise RuntimeError(message)
        except BaseException:
            if process.poll() is None:
                # Keep the verified live Popen parent alive until Windows has
                # also stopped its owned FFmpeg / model grandchildren.
                if os.name=='nt':
                    subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,
                        creationflags=subprocess.CREATE_NO_WINDOW,timeout=10)
                else:process.terminate()
                process.wait(timeout=10)
            raise


def extract(source,shot,folder,fps,root):
    import imageio_ffmpeg,cv2
    path=folder/'input.mp4'
    if not path.exists():
        # Force a known frame timebase and disable B-frames: OpenCV otherwise
        # drops the last frame of some very short, zero-origin trimmed clips.
        count=shot['end']-shot['first']
        filters=f"trim=start_frame={shot['first']}:end_frame={shot['end']},settb=AVTB,setpts=N/({fps}*TB)"
        command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-i',str(source),'-vf',
            filters,'-an','-r',str(fps),'-fps_mode','cfr','-frames:v',str(count),'-c:v','libx264','-bf','0','-crf','10','-pix_fmt','yuv420p',str(path)]
        child(command,folder,root,'视频抽帧')
    cap=cv2.VideoCapture(str(path));count=0
    while cap.read()[0]:count+=1
    cap.release()
    if count!=shot['end']-shot['first']:raise ValueError('镜头抽帧数量不一致')
    if count<round(fps):
        padded=folder/'input-padded.mp4'
        if not padded.exists():
            child([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-i',str(path),'-vf',f'fps={fps},tpad=stop_mode=clone:stop={round(fps)-count}',
                '-frames:v',str(round(fps)),'-an','-c:v','libx264','-bf','0','-crf','10',str(padded)],folder,root,'短镜头补帧')
        return padded
    return path


def camera_batch(folder):
    import previs_model
    shots=read_json(folder/'shots.json',{})['shots']
    requested=read_json(folder/'job.json',{}).get('retake_shot')
    model=None
    for index in range(1,len(shots)+1):
        if requested is not None and index!=requested:continue
        cancel(folder)
        part=folder/f'shot-{index:02d}'
        target=part/'da3-raw.npz'
        if target.is_file():
            continue
        atomic_json(folder/'progress.json',dict(state='running',shot_index=index,progress=.72+.08*(index-1)/len(shots),
                    message=f'镜头 {index}/{len(shots)} · 相机估计'))
        if model is None:
            resource=previs_model.locate()
            if resource is None:raise ValueError('请先安装相机资源包')
            with measured(part,'加载相机模型'):
                model=previs_model.load_model(resource,lambda:cancel(folder))
        with measured(part,'镜头相机推理'):
            previs_model.infer_with_model(part/'input.mp4',target,model,lambda:cancel(folder))


def step(job_path,operation):
    folder=Path(job_path).parent;job=read_json(job_path,{})
    if operation=='cameras':
        return camera_batch(folder)
    import video_worker as video,people_worker,previs_model
    if operation=='analyze':
        try:people_worker.analyze(job_path,video,character_fallback=True)
        except ValueError as error:
            if not str(error).startswith('未找到持续可见'):raise
            atomic_json(folder/'no-people.json',dict(reason=str(error)))
    elif operation=='body':
        manifest=read_json(folder/'people.json',{})
        if not manifest:return
        focus=shot_focus(folder,manifest,job)
        job.update(people_manifest=str(folder/'people.json'),people_manifest_sha256=file_hash(folder/'people.json'),people_ids=focus['selected_ids'])
        atomic_json(job_path,job)
        (folder/'people-first-attempt.json').unlink(missing_ok=True)
        people_worker.recover(job_path,video,previs_attempt='initial')
    elif operation=='retry-body':
        people_worker.recover(job_path,video,previs_attempt='retry')
    elif operation=='pair':
        from previs_closeint_contact import run_for_shot
        run_for_shot(folder,folder.parent,job,job['pair_shot_fps'],job['pair_frame_count'],child,
                     cancel=lambda:cancel(folder.parent),
                     notify=lambda message:atomic_json(folder/'progress.json',dict(state='running',message=message)))
    elif operation=='camera':
        resource=previs_model.locate()
        if resource is None:raise ValueError('请先安装相机资源包')
        previs_model.infer(folder/'input.mp4',folder/'da3-raw.npz',resource)


def shot_focus(folder,manifest,job):
    from people_focus import select_tracks
    count=None
    # Very short inference clips are padded to one second. Bounding boxes
    # drifting over that frozen tail are not observations in the actual shot.
    if Path(manifest.get('source','')).name=='input-padded.mp4' and (folder/'input.mp4').is_file():
        import cv2,math
        cap=cv2.VideoCapture(str(folder/'input.mp4'))
        try:
            rate=cap.get(cv2.CAP_PROP_FPS)
            frames=cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if rate>0 and frames>0 and math.isfinite(frames/rate):
                count=max(1,math.ceil(frames/rate*manifest['fps']-1e-5))
        finally:
            cap.release()
    source=folder/'input.mp4'
    focus=select_tracks(manifest,job.get('people_focus','KEY'),frame_count=count,
                        video=source if source.is_file() else None)
    if focus['policy']=='ALL' and source.is_file() and len(manifest.get('tracks',[]))>2:
        # Outline fitting needs a positive source-motion witness, independently
        # of whether a background actor was eligible for filtering.
        geometric=select_tracks(manifest,'KEY',frame_count=count)
        candidates=[i for i,track in enumerate(manifest['tracks'])
                    if geometric['reasons'][track['id']]=='background_scale_and_motion']
        if candidates:
            from people_focus_travel import confirm
            for i in confirm(source,manifest,candidates,count):
                focus['reasons'][manifest['tracks'][i]['id']]='source_confirmed_travel'
    if job.get('world_cast'):
        from previs_shot_world import verified_principals
        confirmed=verified_principals(manifest,job['world_cast'])
        for track in confirmed:
            if track in focus['suppressed_ids'] and focus['reasons'].get(track)=='background_scale_and_motion':
                focus['suppressed_ids'].remove(track)
                focus['selected_ids'].append(track)
                focus['reasons'][track]='observed_principal'
        focus['semantic_tracks']=confirmed
    for person in manifest.get('tracks',[]):
        if person.get('region_confirmed') and person['id'] not in focus['selected_ids']:
            focus['selected_ids'].append(person['id'])
            focus['suppressed_ids'].remove(person['id'])
            focus['reasons'][person['id']]='confirmed_person_hint'
    if (job.get('motion_profile')=='SIMPLIFIED' and job.get('block_model')=='REFERENCE'
            and not job.get('preserve_existing_cast') and len(focus['selected_ids'])>1):
        from previs_edge_presence import review as review_edges
        review_edges(folder,manifest,job,focus)
    atomic_json(folder/'people-focus.json',focus)
    return focus


def _verified_body(row):
    # A crash can leave a nonempty but truncated file. Use the same commit
    # marker and two-file validation as normal video inference.
    from video_worker import cache_valid
    path = Path(row.get('skeleton') or '')
    return cache_valid(path.parent, 'skeleton', path.name)


def body_ready(folder,manifest,focus):
    """Recovery checkpoints partial summaries too. Only reuse complete source runs."""
    summary=read_json(folder/'people-result.json',{})
    original=summary.get('completion',{}).get('original_result')
    raw=read_json(original,{}) if original else summary
    if not raw or summary.get('failures') or raw.get('failures') or raw.get('source')!=manifest.get('source'):
        return False
    expected={(track['id'],i,run['first'],run['end'])
              for track in manifest['tracks'] if track['id'] in focus['selected_ids']
              for i,run in enumerate(track['runs'])}
    collected=set()
    for row in raw.get('results',[]):
        # Composition consumes every cached row for the original scale/camera
        # solve, then filters actor references. A suppressed person's missing
        # cache must trigger recovery too, before composition reads that row.
        if not _verified_body(row):
            return False
        key=(row.get('person_id'),row.get('run'),row.get('first'),row.get('end'))
        if key in expected:
            collected.add(key)
    return bool(expected) and expected==collected


def _supervise_people_step(command, part, folder, stage, span, shot, progress):
    """One fresh, smaller retry for interrupted or retryable body segments only."""
    body = command[-1] == 'body'
    try:
        child(command, part, folder, stage, progress_span=span)
    except NativeProcessExit as stopped:
        cancel(folder)
        if not body or not checkpoint_interrupted_body(part, stopped.returncode):
            raise
    if not body:
        return
    failures = read_json(part/'people-result.json', {}).get('failures', [])
    issue = next((f['device_issue'] for f in failures if f.get('device_issue')), None)
    if issue:
        record_device_issue(folder, issue)
    if not any(f.get('retryable') for f in failures):
        return
    cancel(folder)
    progress(span[1], f'镜头 {shot} · 正在小批次恢复未完成动作')
    try:
        child([*command[:-1], 'retry-body'], part, folder, '动作恢复', progress_span=(span[1],span[1]))
    except NativeProcessExit as stopped:
        cancel(folder)
        raise RuntimeError(f'{stopped}。已保留完成记录，可改用“主要人物”后重试。') from stopped


def checkpoint_interrupted_body(folder, returncode=None):
    """Hand only unfinished runs of the interrupted attempt to the existing retry worker."""
    job = read_json(folder/'job.json', {})
    manifest_path = folder/'people.json'
    partial = read_json(folder/'people-result.json', {})
    writer = read_json(folder/'process.json', {}).get('pid')
    if (not writer or partial.get('attempt_pid') != writer or partial.get('completion')
            or not manifest_path.is_file() or job.get('people_manifest') != str(manifest_path)
            or partial.get('manifest_hash') != job.get('people_manifest_sha256')
            or partial.get('manifest_hash') != file_hash(manifest_path)):
        return False
    manifest = read_json(manifest_path, {})
    results = partial.get('results')
    failures = partial.get('failures')
    if not isinstance(results,list) or not isinstance(failures,list):
        return False
    known = {(t['id'],i):(r['first'],r['end']) for t in manifest.get('tracks',[])
             if t['id'] in job.get('people_ids',[]) for i,r in enumerate(t['runs'])}
    seen = set()
    for row in results + failures:
        if not isinstance(row,dict):
            return False
        key = row.get('person_id'),row.get('run')
        if key not in known or key in seen:
            return False
        if 'first' in row and (row['first'],row.get('end')) != known[key]:
            return False
        seen.add(key)
    if returncode is not None:
        # Put damaged runs back in the single retry, retaining healthy runs
        # in manifest order. The old cache itself is never overwritten.
        verified = []
        for row in results:
            if _verified_body(row):
                verified.append(row)
            else:
                seen.remove((row['person_id'], row['run']))
        results = partial['results'] = verified
    missing = [dict(person_id=t['id'], run=index, first=run['first'], end=run['end'],
                    message='动作子进程意外退出，片段未完成', error_type='NativeProcessExit',
                    retryable=True, fallback_allowed=True)
               for t in manifest['tracks'] if t['id'] in job['people_ids']
               for index,run in enumerate(t['runs']) if (t['id'],index) not in seen]
    if not missing:
        return False
    if returncode is not None:
        partial['interrupted_worker'] = dict(exit_code=returncode, pid=writer,
                                             saved=len(results), unfinished=len(missing))
    partial['failures'].extend(missing)
    atomic_json(folder/'people-first-attempt.json',partial)
    atomic_json(folder/'people-result.json',partial)
    return True


def retake_room_plan(current, saved, shot_id):
    """Restore only previously verified local room links for untouched receiving shots."""
    if saved.get('schema')!=current.get('schema') or saved.get('cut_key')!=current.get('cut_key'):
        return current
    links=list(current.get('place_links',[]))
    views=[dict(v) for v in current.get('views',[])]
    by_id={str(v['shot']):v for v in views}
    for link in saved.get('place_links',[]):
        pair=link.get('shots',[])
        if not link.get('local_only') or len(pair)!=2 or str(pair[1])==str(shot_id) or link in links:
            continue
        first,second=(by_id.get(str(s),{}) for s in pair)
        donor,recipient=first.get('place'),second.get('place')
        if not donor or not recipient:continue
        second['place']=donor
        links.append(link)
    if links==current.get('place_links',[]):return current
    places={}
    for view in views:
        if view.get('place'):places.setdefault(view['place'],[]).append(view['shot'])
    return dict(current,views=views,places=places,place_links=links)


def _retake_room_source(baseline, spec, retake):
    if retake<=1:return None
    donor=baseline['shots'][retake-2]
    sid=str(donor['id'])
    for report in spec.get('reports',[]):
        if str(report.get('shot_id'))!=sid:continue
        # Earlier no-Qwen jobs stored measured patches without naming the room.
        # The fitter verifies their geometry and the images from both cuts.
        if report.get('enclosure') or (report.get('grounded') and report.get('source_palette_frames')
                                      and report.get('background_depth_min',0)>0):
            rows=[r for r in spec.get('objects',[]) if str(r.get('shot_id'))==sid]
            return donor,rows,report
    return None


def attach_blockout(folder,data,enabled=True,checkpoint=None,previous_room=None):
    """Reuse the completed local camera/depth observations for coarse scenery."""
    data=dict(data,include_blockout=bool(enabled))
    if enabled:
        from blockout_fit import generate
        generate(folder/'previs.json',folder/'blockout.json','AUTO',checkpoint or (lambda:None),
                 enhanced=data.get('enhanced_blockout',True),previs_data=data,previous_room=previous_room)
        data['blockout']=str(folder/'blockout.json')
        from previs_corridor_camera import refine as refine_corridor_camera
        refine_corridor_camera(data,folder,checkpoint or (lambda:None))
    else:data.pop('blockout',None)
    atomic_json(folder/'previs.json',data)
    return data


def recovery_status(folder, data):
    recovered = fallback = unavailable = 0
    issues = {}
    first_error = ''
    has_body = False
    for shot in data['shots']:
        part = folder/f"shot-{int(shot['id']):02d}"
        initial = read_json(part/'people-first-attempt.json', {}).get('failures', [])
        remaining = read_json(part/'people-result.json', {}).get('failures', [])
        observed = {(row['person_id'],row['run']) for row in shot.get('body_recovery',{}).get('fallback_runs', [])}
        has_body |= any(not actor.get('schematic') for actor in shot['actors']) or bool(observed)
        if not initial and not remaining:
            continue
        missing = {(row['person_id'],row['run']) for row in remaining}
        recovered += sum((row['person_id'],row['run']) not in missing for row in initial)
        fallback += len(missing & observed)
        unavailable += len(missing - observed)
        for row in initial + remaining:
            if row.get('device_issue'):
                issue = row['device_issue']
                record_device_issue(folder,issue)
                issues[issue['code']] = issue['message']
        if remaining and not first_error:
            row = remaining[0]
            reason = row.get('device_issue',{}).get('message') or ' '.join(row['message'].split())[:150]
            first_error = f"镜头 {shot['id']} · 人物 {row['person_id']} · {reason}"
    if unavailable and not has_body:
        reasons = [first_error, *(message for message in issues.values() if message not in first_error)]
        raise RuntimeError('未取得可用的人物动作。'+' · '.join(reasons))
    notes = []
    if recovered:notes.append(f'自动恢复 {recovered} 段动作')
    if fallback:notes.append(f'{fallback} 段使用二维姿态估计')
    if unavailable:notes.append(f'{unavailable} 段人物动作未能恢复')
    notes.extend(issues.values())
    return ' · '.join(notes)


def prepare_shots(job,folder,source,progress):
    import shot_detection
    import numpy as np
    cancel(folder)
    supplied=job.get('shot_manifest')
    local=folder/'shots.json'
    use_semantics=not job.get('fast_mode')
    if not supplied and not job.get('analyze_shots'):
        raise ValueError('请先解析视频镜头')
    newly_analyzed = not supplied and not local.is_file()
    if newly_analyzed:
        from shot_worker import analyze
        raw=analyze(source,folder,lambda:cancel(folder),lambda value,message:progress(.12*value,message),use_semantics=use_semantics)
    else:
        path=Path(supplied) if supplied else local
        import json,hashlib
        try:
            captured=path.read_bytes()
            raw=shot_detection.validate(json.loads(captured))
        except (OSError,UnicodeError,json.JSONDecodeError) as error:
            raise ValueError('无法读取镜头数据，请重新解析') from error
        digest=file_hash(source)
        if Path(raw['source']).resolve()!=source.resolve() or raw.get('source_sha256',digest if supplied else None)!=digest:
            raise ValueError('视频已更换，请重新解析镜头')
        if supplied and hashlib.sha256(captured).hexdigest()!=job.get('shot_manifest_sha256'):
            raise ValueError('镜头范围已变更，请重试')
        raw=dict(raw,source_sha256=digest)
        if path.resolve()!=local.resolve():
            atomic_json(local,raw)
    import scene_continuity
    if not scene_continuity.valid(raw):
        raw['scene_continuity']=scene_continuity.analyze(source,raw,lambda:cancel(folder),use_semantics=use_semantics)
        atomic_json(local,raw)
    elif use_semantics and not newly_analyzed and scene_continuity.attach_performance(source,raw,raw['scene_continuity'],lambda:cancel(folder)):
        atomic_json(local,raw)
    timings = raw['scene_continuity'].get('performance_candidates', {}).get('diagnostic_stages')
    if timings:
        (folder/'qwen').mkdir(exist_ok=True)
        atomic_json(folder/'qwen/diagnostic-stages.json', timings)
    if raw.get('exposure_clock'):
        return raw
    times=np.asarray(raw['timestamps_s'],dtype=float)
    # Older saved shot lists may already have a uniform editing timeline.
    # Their original presentation times survive independently of the user's cuts.
    actual=np.asarray(raw.get('source_pts_s',raw['timestamps_s']),dtype=float)
    if actual.shape!=times.shape or not np.isfinite(actual).all() or (np.diff(actual)<=0).any():
        raise ValueError('原片逐帧时码与已保存的镜头数量不一致')
    source_times=actual-actual[0]
    if not np.allclose(np.diff(source_times),1/raw['fps'],atol=.002):
        from previs_exposure_clock import conform
        raw=conform(raw,source,lambda:cancel(folder),source_times)
        atomic_json(local,raw)
    return raw


def run(job_path):
    from compute_devices import capture_cuda_scope
    cuda_scope = capture_cuda_scope()
    from ort_compat import configure
    configure()
    import previs_model,previs_compose
    from runtime import exclusive_runtime
    folder=Path(job_path).parent;job=read_json(job_path,{});source=Path(job['input'])
    def progress(value,message):atomic_json(folder/'progress.json',dict(state='running',progress=value,message=message))
    with measured(folder,'准备镜头'):
        from source_plate import recognition_source
        source=recognition_source(job,folder,lambda:cancel(folder))
        import previs_semantics
        token=previs_semantics.HELD_ITEMS.set(job.get('held_prop_mode')!='OFF')
        try:
            raw=prepare_shots(job,folder,source,progress)
        finally:
            previs_semantics.HELD_ITEMS.reset(token)
    digest=raw['source_sha256']
    retake=job.get('retake_shot')
    baseline=None
    if retake is not None:
        if type(retake) is not int or not 1<=retake<=len(raw['shots']):
            raise ValueError('所选镜头已变更')
        baseline=read_json(job['retake_base'],{})
        if (baseline.get('source_sha256')!=digest or
                [(s['first'],s['end']) for s in baseline.get('shots',[])]!=[(s['first'],s['end']) for s in raw['shots']]):
            raise ValueError('原预演与当前分镜不一致，请重新生成整段预演')
    # New submissions always carry their resolved scope. A fieldless job is
    # a legacy replay; a single-shot replay can also recover its saved scope.
    job.setdefault('people_focus',(baseline or {}).get('people_focus','KEY'))
    analysis_share=.12 if job.get('analyze_shots') and not job.get('shot_manifest') else 0.
    cancel(folder)
    with exclusive_runtime('camera-previs'):
        if previs_model.locate() is None:raise ValueError('请先安装相机资源包')
        previous_anthropomorphic=False
        semantics=raw['scene_continuity'].get('performance_candidates') or {}
        shot_world={str(s['shot']):s for s in semantics.get('shots',[]) if s.get('entities') or s.get('temporal_observations')}
        court_views={str(s.get('shot')):s for s in semantics.get('shots',())}
        for i,shot in enumerate(raw['shots']):
            if retake is not None and i+1!=retake:
                previous_anthropomorphic=bool(baseline['shots'][i].get('role_manifest'))
                continue
            cancel(folder);part=folder/f'shot-{i+1:02d}';part.mkdir(exist_ok=True)
            span = (.72-analysis_share)/len(raw['shots'])
            low = analysis_share+i*span
            progress(low,f"镜头 {i+1}/{len(raw['shots'])}")
            prepared=extract(source,shot,part,raw['fps'],folder)
            payload=dict(job,input=str(prepared),device='cuda',check_runtime=False,static_camera=True,detect_hands=False,compatibility_glb=False,feature_batch_size=4)
            observation=shot_world.get(str(shot['id']))
            if (4<=shot['end']-shot['first']<=.76*raw['fps'] and job.get('people_focus')=='ALL' and
                    job.get('block_model')=='REFERENCE' and not job.get('preserve_existing_cast')
                    and not job.get('fast_mode') and not job.get('person_hints')):
                import previs_court_insert
                payload['court_witness']=previs_court_insert.witness(court_views.get(str(shot['id']),{}))
                if payload['court_witness']:
                    payload.update(court_source=str(source),court_start=shot['first'])
            if (observation and job.get('people_focus')=='ALL' and
                    job.get('block_model')=='REFERENCE' and not job.get('preserve_existing_cast')
                    and not job.get('fast_mode') and not job.get('person_hints')):
                contexts = (observation, observation.get('video_check') or {})
                payload['travelling_cast'] = any((r.get('layout') or {}).get('camera') in
                    ('tracking','following','handheld','dolly') for r in contexts)
            if observation:
                payload['world_cast']=dict(entities=observation.get('entities',[]),temporal_observations=observation.get('temporal_observations',[]),times=[
                    (f-1-shot['first'])/raw['fps'] for f in observation['frames'] if shot['first']<f<=shot['end']])
            payload.update(previous_anthropomorphic=previous_anthropomorphic,pair_shot_fps=raw['fps'],
                           pair_frame_count=shot['end']-shot['first'])
            payload.pop('people_operation',None);atomic_json(part/'job.json',payload)
            for operation,artifact in [('analyze','people.json'),('body','people-result.json')]:
                cancel(folder)
                if (part/'no-people.json').exists():continue
                if operation=='body':
                    people=read_json(part/'people.json',{})
                    focus=shot_focus(part,people,payload)
                    if body_ready(part,people,focus):continue
                elif (part/artifact).exists():continue
                stage={'analyze':'人物跟踪','body':'动作生成'}[operation]
                stage_span = (low, low+.5*span) if operation=='analyze' else (low+.5*span, low+span)
                command=[sys.executable,'-X','utf8','-E','-s','-B',str(Path(__file__).resolve()),
                         '--job',str(part/'job.json'),'--step',operation]
                _supervise_people_step(command,part,folder,stage,stage_span,i+1,progress)
            people=read_json(part/'people.json',{})
            if not payload.get('fast_mode') and any(len(group['members'])==2 for group in people.get('contact_groups', ())):
                cancel(folder)
                progress(low+span,f'镜头 {i+1} · 正在做双人互动恢复')
                child([sys.executable,'-X','utf8','-E','-s','-B',str(Path(__file__).resolve()),
                       '--job',str(part/'job.json'),'--step','pair'],part,folder,'双人互动恢复')
            previous_anthropomorphic=any(track.get('role_type')=='anthropomorphic'
                                        for track in people.get('tracks',[]))
        wanted=[retake] if retake else range(1,len(raw['shots'])+1)
        if any(not (folder/f'shot-{i:02d}'/'da3-raw.npz').is_file() for i in wanted):
            child([sys.executable,'-X','utf8','-E','-s','-B',str(Path(__file__).resolve()),'--job',str(job_path),'--step','cameras'],folder,folder,'相机估计')
        from previs_repeat_exposure import repeats
        exposure_shots = [raw['shots'][i-1] for i in wanted]
        for shot in exposure_shots:
            shot.pop('repeated_exposures',None)
        repeats(source, exposure_shots, lambda:cancel(folder))
        atomic_json(folder/'shots.json',raw)
        progress(.85,'对齐相机与人物位置')
        signature=job.get('cast_signature') or ['',[]]
        stock=job.get('motion_profile','STANDARD')=='SIMPLIFIED' and not signature[0]
        saved_height=bool((baseline or {}).get('height_scaling',False))
        height_scaling=stock and bool(job.get('height_scaling',saved_height if baseline else True))
        height_excluded=tuple(str(identity) for identity,name in signature[1] if name)
        relative_height=dict(height_scaling=height_scaling,height_excluded=height_excluded,
                             block_model=job.get('block_model','CLASSIC') if job.get('motion_profile')=='SIMPLIFIED' else None)
        with measured(folder,'对齐相机与人物位置'):
            data=previs_compose.compose(folder,lambda:cancel(folder),retake=retake,baseline=baseline,**relative_height)
        data['height_scaling']=height_scaling
        cancel(folder)
        if raw.get('exposure_clock'):
            data['exposure_clock']=raw['exposure_clock']
            data['source_pts_s']=raw['source_pts_s']
        data['scene_continuity']=raw['scene_continuity']
        if retake:
            data['scene_continuity']=retake_room_plan(raw['scene_continuity'],baseline.get('scene_continuity') or {},
                                                       baseline['shots'][retake-1]['id'])
        data['fast_mode']=bool(job.get('fast_mode'))
        data.update(pose_sampling=job.get('pose_sampling','DEDUP'),enhanced_blockout=job.get('enhanced_blockout',True),cast_signature=job.get('cast_signature',['',[]]),block_model=job.get('block_model','CLASSIC'),motion_profile=job.get('motion_profile','STANDARD'),character_model=job.get('character_model','Y_BOT'),people_focus=job['people_focus'])
        if data['motion_profile']=='STANDARD':
            from previs_standard import refine
            progress(.9,'核对标准角色姿态')
            data=refine(data,folder/'standard-refinement',lambda:cancel(folder),
                        lambda i,n:progress(.9+.05*i/n,'核对标准角色姿态'),
                        **({'context_shots':baseline['shots']} if retake else {}))
        from previs_presence import refine as refine_presence
        data=refine_presence(data,folder/'presence',lambda:cancel(folder))
        from previs_paired_heads import refine as refine_pair
        from previs_track_tail import refine_shot
        from previs_foreground_pass import refine as refine_pass
        spikes = (raw.get('detection') or {}).get('continuous_spikes') or ()
        transitions = (raw.get('detection') or {}).get('gradual') or ()
        for shot in data['shots']:
            # Only pass transition evidence for boundaries retained by this edit.
            nearby = [dict(kind=t['kind'], cut=t['frame']+1,
                           first=max(shot['first'], t['first'])+1, last=min(shot['end'],t['last']+1))
                      for t in transitions if isinstance(t,dict) and t.get('kind') in ('wipe','dissolve')
                      and all(type(t.get(k)) is int for k in ('frame','first','last'))
                      and t['first'] < t['frame'] < t['last']
                      and t['frame'] in (shot['first'],shot['end'])]
            if nearby:
                shot['transition_edges'] = nearby[:2]
            # Preserve the original exposure transition in Blender time, including
            # for a retained continuous shot that lost all its body tracks.
            registered = [i + 1 for i in spikes if shot['first'] < i < shot['end']]
            if registered:
                shot['continuous_spikes'] = registered
            if not shot.get('actors') or (retake and int(shot['id']) != retake):
                continue
            shot_folder = folder/f"shot-{int(shot['id']):02d}"
            if data['people_focus'] == 'KEY':
                refine_shot(shot,shot_folder,data,folder/'presence',lambda:cancel(folder))
            elif data['people_focus']=='ALL' and data['motion_profile']=='SIMPLIFIED':
                if data.get('block_model')=='REFERENCE' and not any(data.get('cast_signature') or ()):
                    from previs_returning_crop import recover as recover_return
                    from previs_borne_turn import recover as recover_turn
                    recover_return(shot,shot_folder,data,folder/'presence',lambda:cancel(folder))
                    recover_turn(shot,shot_folder,data,folder/'presence',lambda:cancel(folder))
                    from previs_knee_prefix import recover as recover_knee
                    recover_knee(shot,shot_folder,data,folder/'presence')
                from previs_interior_tail import recover as recover_interior_tail
                recover_interior_tail(shot,shot_folder,data,folder/'presence',lambda:cancel(folder))
                if len(shot['actors'])>=6:
                    from previs_formation_tail import recover as recover_formation_tail
                    recover_formation_tail(shot,shot_folder,data,folder/'presence',lambda:cancel(folder))
            refine_pair(shot,shot_folder,data,folder/'presence',lambda:cancel(folder))
            if data['people_focus'] == 'KEY':
                refine_pass(shot,shot_folder,data,lambda:cancel(folder))
        if data['people_focus']=='KEY':
            from previs_within_shot import refine_shot as refine_within_shot, reconcile_fragments
            reconcile_fragments(data,folder,folder/'presence',lambda:cancel(folder),baseline['shots'] if retake else None)
            for shot in data['shots']:
                refine_within_shot(shot,folder/f"shot-{int(shot['id']):02d}",data,folder/'presence',lambda:cancel(folder))
        from previs_cut_continuity import refine as refine_cut_continuity
        refine_cut_continuity(data,folder/'presence',lambda:cancel(folder),baseline['shots'] if retake else None)
        from previs_exposure_silhouette import refine as refine_exposure
        refine_exposure(data,folder/'presence',lambda:cancel(folder),baseline['shots'] if retake else None)
        from previs_reverse_profiles import refine as refine_reverse
        if refine_reverse(data,lambda:cancel(folder),baseline['shots'] if retake else None):
            from previs_occluded_passer import refine as refine_passer
            refine_passer(data,folder/'presence',lambda:cancel(folder),baseline['shots'] if retake else None)
            from previs_wardrobe_continuity import refine as refine_wardrobe
            refine_wardrobe(data,lambda:cancel(folder),baseline['shots'] if retake else None)
        if data['motion_profile']=='SIMPLIFIED' and data['block_model'] in ('REFERENCE','RIGIFY'):
            from previs_interaction_heads import refine as refine_interaction_heads
            for shot in data['shots']:
                if retake and int(shot['id']) != retake:
                    continue
                refine_interaction_heads(shot,folder/f"shot-{int(shot['id']):02d}",data,
                                         folder/'presence',lambda:cancel(folder))
        if data['motion_profile']=='SIMPLIFIED' and data['block_model'] in ('REFERENCE','RIGIFY'):
            from previs_traveller_outline import measure as measure_travelling_garment
            for shot in data['shots']:
                if retake and int(shot['id'])!=retake:continue
                measure_travelling_garment(shot,folder/f"shot-{int(shot['id']):02d}",
                                           (data['width'],data['height']),data['fps'],lambda:cancel(folder))
        if data['motion_profile']=='SIMPLIFIED' and data['block_model'] in ('REFERENCE','RIGIFY'):
            from previs_source_cropped_face import refine as refine_cropped_face
            for shot in data['shots']:
                refine_cropped_face(shot,folder/f"shot-{int(shot['id']):02d}",data['source'],data['fps'],lambda:cancel(folder))
            from previs_occluded_passer import recover_countershot
            recover_countershot(data,folder/'presence',lambda:cancel(folder),baseline['shots'] if retake else None)
        if data['motion_profile']=='SIMPLIFIED' and data['block_model'] in ('REFERENCE','RIGIFY'):
            from previs_low_light_gap import recover as recover_low_light_gap
            for shot in data['shots']:
                if retake and int(shot['id']) != retake:
                    continue
                out=folder/'presence'/f"shot-{int(shot['id']):02d}"/'low-light-gap'
                shot['actors'].extend(recover_low_light_gap(shot,folder/f"shot-{int(shot['id']):02d}",out,
                                                          data['source'],data['fps'],lambda:cancel(folder)))
        if (data['motion_profile']=='SIMPLIFIED' and data['block_model']=='REFERENCE'
                and data['people_focus']=='ALL' and not any(data.get('cast_signature',()))
                and not job.get('preserve_existing_cast')):
            from previs_frame_continuity import prepare
            prepare(data, folder, lambda:cancel(folder), retake=retake)
            from previs_crossing_identity import apply as resolve_crossings
            resolve_crossings(data, folder, lambda:cancel(folder), folder/'presence', retake=retake)
            if job.get('include_blockout', True) and job.get('held_prop_mode','AUTO') == 'AUTO':
                from previs_table_dialogue import collect as observe_dialogue
                observe_dialogue(data,folder,lambda:cancel(folder),retake=retake)
        from previs_pose_witness import collect as verify_pose
        progress(.95,'独立姿态模型复核可见关节')
        data['pose_verification'] = (dict(state='fast_mode') if data['fast_mode'] else
                                     verify_pose(data,folder/'pose-witness',lambda:cancel(folder)))
        if job.get('include_blockout',True) and data['enhanced_blockout']:
            from previs_grasp_observation import collect as observe_grasps
            data['grasp_verification'] = observe_grasps(data,folder,lambda:cancel(folder))
            from previs_solid_observation import collect as observe_solids
            progress(.956,'识别原片道具轮廓')
            data['solid_verification'] = observe_solids(data,folder,lambda:cancel(folder),retake=retake)
            from previs_vehicle_boxes import collect as observe_vehicles
            data['vehicle_verification'] = observe_vehicles(data,folder,lambda:cancel(folder))
        from previs_object_tracks import collect as observe_object_motion
        progress(.958,'跟踪机械、车辆和飞行器')
        data['object_motion_review'] = observe_object_motion(data,folder,lambda:cancel(folder),retake=retake,
                                                           regions=job.get('object_regions',()))
        if (job.get('include_blockout',True) and data.get('motion_profile')=='SIMPLIFIED'
                and data.get('block_model')=='REFERENCE' and not any(data.get('cast_signature',()))
                and data.get('people_focus')=='ALL' and job.get('held_prop_mode','AUTO')=='AUTO'
                and not job.get('preserve_existing_cast')):
            import previs_mobile_support
            previs_mobile_support.collect(data,folder,lambda:cancel(folder),retake=retake)
        from previs_object_animation import measure_depths,separate_moving_vehicles
        from previs_vehicle_framing import shot_vehicle_view
        if job.get('include_blockout',True) and not data['enhanced_blockout']:
            from previs_vehicle_boxes import parked_observations
            for shot in data['shots']:
                if not retake or int(shot['id'])==int(retake):
                    shot['vehicle_observations']=parked_observations(shot,data['fps'])
        vehicle_views={str(v['shot']):v for v in (data.get('scene_continuity') or {}).get(
            'performance_candidates',{}).get('shots',())}
        vehicle_tracks={str(s['id']):s.get('vehicle_observations',[]) for s in data['shots']}
        if retake:
            for source_shot in baseline['shots']:
                sid=str(source_shot['id'])
                if int(sid)!=retake and source_shot.get('vehicle_view'):
                    vehicle_views[sid]=dict(vehicle_views.get(sid,{'shot':sid}),vehicle_view=source_shot['vehicle_view'])
                    vehicle_tracks[sid]=source_shot.get('vehicle_observations',[])
        if any(vehicle_tracks.values()):
            from previs_vehicle_identity import refine_vehicle_identity
            from runtime import runtime_root
            vehicle_views=refine_vehicle_identity(data,vehicle_views,vehicle_tracks,folder,runtime_root(),
                                                  lambda:cancel(folder),cuda_scope=cuda_scope)
        for shot in data['shots']:
            if not retake or int(shot['id']) == int(retake):
                shot['vehicle_view']=shot_vehicle_view(vehicle_views,shot['id'],vehicle_tracks)
                separate_moving_vehicles(shot,shot['vehicle_view'],data['fps'])
                from previs_vehicle_persistence import stabilize_vehicles
                stabilize_vehicles(shot,data['fps'],(data['width'],data['height']))
                measure_depths(shot,folder,(data['width'],data['height']))
                if data['people_focus'] == 'ALL' and data['block_model'] == 'REFERENCE':
                    from previs_exit_framing import measure as measure_exit
                    measure_exit(shot, folder/f"shot-{int(shot['id']):02d}", data, lambda:cancel(folder))
        from previs_cropped_walk import observe as observe_cropped_walk
        observe_cropped_walk(data,lambda:cancel(folder),retake)
        if (not retake and data.get('motion_profile') == 'SIMPLIFIED' and data.get('block_model') == 'REFERENCE'
                and data.get('people_focus') == 'ALL' and job.get('held_prop_mode','AUTO') == 'AUTO'
                and not job.get('preserve_existing_cast') and not any(data.get('cast_signature', ()))):
            from previs_detail_forearm import review_edge_tracks
            review_edge_tracks(data, lambda:cancel(folder))
        from previs_footwear import refine as refine_footwear
        refine_footwear(data,lambda:cancel(folder),retake)
        from previs_gesture_palm import collect as collect_gestures
        collect_gestures(data,folder,lambda:cancel(folder),retake)
        if not job.get('preserve_existing_cast'):
            from previs_edge_reach import collect as collect_edge_reach
            collect_edge_reach(data,lambda:cancel(folder),retake)
            from previs_occluding_stride import collect as collect_stride
            collect_stride(data,lambda:cancel(folder),retake)
        from previs_stage_roles import prepare as stage_roles, merge_review as merge_roles
        # Observation runs before attach_blockout. Use the same explicit job
        # flag during both passes, including jobs with scenery disabled.
        data['include_blockout'] = bool(job.get('include_blockout', True))
        data['held_prop_mode']=job.get('held_prop_mode','AUTO')
        if data['held_prop_mode'] not in ('AUTO','OBSERVE','OFF'):
            raise ValueError('无效的手持道具设置')
        with measured(folder,'分析角色主次、分层场地与握持'):
            stage_roles(data,folder,lambda:cancel(folder),retake=retake)
            if job.get('include_blockout',True) and data['enhanced_blockout']:
                from previs_street_context import observe as observe_street
                observe_street(data,lambda:cancel(folder),retake=retake)
                from previs_scene_landmarks import measure_courts
                measure_courts(data,lambda:cancel(folder),retake=retake)
            if data['held_prop_mode']!='OFF':
                from previs_prop_observation import collect as observe_props, merge_review as merge_props
                observe_props(data,folder,lambda:cancel(folder),retake=retake)
                if data['held_prop_mode']=='AUTO':
                    if (job.get('include_blockout',True) and data['block_model']=='REFERENCE'
                            and data['motion_profile']=='SIMPLIFIED' and not job.get('preserve_existing_cast')
                            and not any(data.get('cast_signature', ()))):
                        from previs_string_instrument import collect as observe_instrument
                        observe_instrument(data,lambda:cancel(folder),retake=retake)
                        if data['people_focus']=='ALL':
                            from previs_carried_flag import collect as observe_flag
                            observe_flag(data,lambda:cancel(folder),retake=retake)
                    from previs_prop_posture import prepare as observe_posture
                    observe_posture(data,folder,lambda:cancel(folder),retake=retake)
            if job.get('include_blockout',True):
                from previs_shoulder_touch import prepare as observe_shoulders
                observe_shoulders(data,folder,lambda:cancel(folder),retake=retake)
            if (job.get('include_blockout', True) and data['block_model']=='REFERENCE'
                    and data['motion_profile']=='SIMPLIFIED' and data['people_focus']=='ALL'
                    and not any(data.get('cast_signature', ())) and not job.get('preserve_existing_cast')
                    and data['held_prop_mode']=='AUTO'):
                from previs_fixed_support import collect as observe_support
                from previs_vehicle_contact import collect as observe_vehicles_in_use
                observe_support(data,folder,lambda:cancel(folder),retake=retake)
                from previs_stack_contact import collect as observe_stack
                observe_stack(data,folder,lambda:cancel(folder),retake=retake)
                from previs_acro_support import collect as observe_acro
                observe_acro(data,folder,lambda:cancel(folder),retake=retake)
                if not job.get('preserve_existing_cast'):
                    from previs_floor_motion import collect as observe_floor_motion
                    observe_floor_motion(data,folder,lambda:cancel(folder),retake=retake)
                observe_vehicles_in_use(data,folder,lambda:cancel(folder),retake=retake)
                from previs_tracking_travel import collect as observe_travel
                from previs_industrial_set import collect as observe_industry
                observe_travel(data,folder,lambda:cancel(folder),retake=retake)
                observe_industry(data,folder,lambda:cancel(folder),retake=retake)
                from previs_step_seat import collect as observe_step_seats
                observe_step_seats(data,folder,lambda:cancel(folder),retake=retake)
                from previs_forearm_exchange import collect as observe_exchange
                observe_exchange(data,lambda:cancel(folder),retake=retake)
                from previs_arm_lock import collect as observe_arm_lock
                observe_arm_lock(data,lambda:cancel(folder),retake=retake)
                from previs_paired_grip import collect as observe_paired_grip
                observe_paired_grip(data,lambda:cancel(folder),retake=retake)
            if (not retake and job.get('include_blockout', True) and data['block_model']=='REFERENCE'
                    and data['motion_profile']=='SIMPLIFIED' and not any(data.get('cast_signature', ()))
                    and not job.get('preserve_existing_cast')):
                from previs_detail_observation import collect as observe_details
                with measured(folder,'识别近景肢体、跟拍与手持物'):
                    observe_details(data,folder,lambda:cancel(folder))
        if any(data.get('cast_signature', ())) and not job.get('preserve_existing_cast'):
            from previs_gesture_hands import prepare as measure_hands
            with measured(folder,'识别可见手势'):
                try:
                    measure_hands(data,folder,lambda:cancel(folder),retake)
                except (OSError, json.JSONDecodeError):
                    pass
        if not job.get('preserve_existing_cast') and job.get('include_blockout',True):
            from previs_layered_profile import measure as measure_layered
            for shot in data['shots']:
                if not retake or int(shot['id'])==int(retake):
                    measure_layered(shot,folder/f"shot-{int(shot['id']):02d}",data,lambda:cancel(folder))
        from motionbricks_client import status as motionbricks_status
        data['motionbricks'] = {'enabled': not data['fast_mode'] and motionbricks_status()['ready'],
                                'mode': 'source_verified_arms_v1'}
        recovery=recovery_status(folder,data)
        if recovery:data['recovery_notice']=recovery
        atomic_json(folder/'previs.json',data)
        if job.get('include_blockout',True):
            progress(.96,'整理场景白模')
        with measured(folder,'整理场景白模'):
            previous_room=None
            if retake and baseline.get('blockout'):
                previous_spec=read_json(baseline['blockout'],{})
                reports=previous_spec.get('reports',[])
                data['retake_catwalk']=any(r.get('mode')=='CATWALK' for r in reports)
                data['retake_cabin_shots']=[r['shot_id'] for r in reports if r.get('cabin_context')]
                previous_room=_retake_room_source(baseline,previous_spec,retake)
                atomic_json(folder/'previs.json',data)
            data=attach_blockout(folder,data,enabled=job.get('include_blockout',True),checkpoint=lambda:cancel(folder),
                                 **({'previous_room':previous_room} if previous_room else {}))
            if data.get('blockout'):
                from previs_seat_occlusion import refine as refine_near_seats
                if refine_near_seats(data,lambda:cancel(folder)):
                    from previs_partition_entry import measure as measure_entry
                    from previs_crossing_source import measure as measure_crossing
                    check_crossing = data['motion_profile']=='SIMPLIFIED' and data['block_model'] in ('REFERENCE','RIGIFY')
                    for shot in data['shots']:
                        directory = folder / f"shot-{int(shot['id']):02d}"
                        measure_entry(shot, directory, data['fps'], lambda: cancel(folder))
                        if check_crossing and (retake is None or int(shot['id']) == retake):
                            measure_crossing(shot, directory, data['fps'], lambda: cancel(folder))
                    atomic_json(folder/"previs.json",data)
                if retake is None and not job.get('preserve_existing_cast'):
                    from previs_lane_ball import collect as observe_release
                    from previs_lane_view import collect as observe_lane_view
                    if (observe_release(data,lambda:cancel(folder)) or
                            observe_lane_view(data,lambda:cancel(folder))):
                        atomic_json(folder/"previs.json",data)
        if (job.get('include_blockout',True) and not job.get('preserve_existing_cast')
                and data.get('blockout') and data['held_prop_mode']=='AUTO'):
            from previs_insert_motion import collect as observe_local_motion
            with measured(folder,'核对局部主体与接触面'):
                observe_local_motion(data,folder,lambda:cancel(folder),retake)
            if any(s.get('local_motion') for s in data['shots']):
                atomic_json(folder/'previs.json',data)
        if file_hash(source)!=digest:raise ValueError('原视频已变化，未应用结果')
        cancel(folder)
        incomplete=sum(bool(s['limitations']) for s in data['shots'])
        empty_shots, inserts = _insert_status(data['shots'])
        message='预演已就绪'
        if recovery:message+=' · '+recovery
        elif incomplete:message+=f' · {incomplete} 镜头需校正'
        if inserts:message+=f' · {len(inserts)} 个手部特写'
        if empty_shots:
            message += ' · 本次未生成人物' if len(empty_shots) == len(data['shots']) else f' · {len(empty_shots)} 镜头未生成人物'
        response=dict(ok=True,state='completed',message=message,previs_result=str(folder/'previs.json'),
                      shot_manifest=str(folder/'shots.json'),incomplete_shots=incomplete,
                      empty_actor_shots=empty_shots,hand_insert_shots=inserts)
        if retake:
            old_shot=baseline['shots'][retake-1]
            baseline['shots'][retake-1]=data['shots'][0]
            baseline['held_prop_mode']=data['held_prop_mode']
            merge_roles(baseline,data,retake)
            if data['held_prop_mode']!='OFF':
                baseline['prop_review']=merge_props(baseline,data,retake)
            if data.get('blockout') or baseline.get('blockout'):
                spec=read_json(baseline['blockout'],{}) if baseline.get('blockout') else dict(schema='octap-blockout-1')
                if not spec:raise ValueError('原预演白模数据缺失，已保留原镜头')
                new=read_json(data['blockout'],{}) if data.get('blockout') else {}
                for field in ('objects','reports'):
                    spec[field]=[r for r in spec.get(field,[]) if str(r.get('shot_id'))!=str(old_shot['id'])]+new.get(field,[])
                atomic_json(folder/'blockout.json',spec)
                baseline['blockout']=str(folder/'blockout.json')
            baseline['raw_shots']=str(folder/'shots.json')
            baseline['scene_continuity']=data['scene_continuity']
            atomic_json(folder/'previs.json',baseline)
            response.update(retake_shot=retake,message=f'镜头 {retake} 重算完成，等待预览')
            if inserts:
                response['message'] += ' · 手部特写'
            if empty_shots:
                response['message'] += ' · 未生成人物'
            if job.get('preserve_existing_cast') is True and job.get('person_hints'):
                response['preserve_existing_cast']=True
        if not retake:
            # Keep a single verified local original outside disposable jobs.
            if __package__:
                from .previs_resume import retain
            else:
                from previs_resume import retain
            try:
                retain(source,digest)
            except OSError:
                pass
        if recovery:response['recovery_notice']=recovery
        atomic_json(folder/'result.json',response);atomic_json(folder/'progress.json',dict(response,progress=1));return response


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True,type=Path);parser.add_argument('--step',choices=['analyze','body','retry-body','pair','camera','cameras']);args=parser.parse_args()
    try:
        from version_guard import validate
        validate(read_json(args.job,{}))
        if args.step:step(args.job,args.step)
        else:
            with measured(args.job.parent,'预演工作进程'):
                run(args.job)
    except Exception as error:
        response=dict(ok=False,state='cancelled' if isinstance(error,InterruptedError) else 'failed',message=str(error))
        if response['state']=='failed':
            from compute_devices import runtime_issue
            issue=runtime_issue(error)
            if issue:
                response['device_issue']=issue
                if args.step:response.update(detail=str(error),message=issue['message'])
        if args.step:atomic_json(args.job.parent/'step-error.json',response)
        # The camera batch runs against the outer job. Only the supervisor
        # may publish its final state after all child processes have stopped.
        if args.step!='cameras':
            atomic_json(args.job.parent/'result.json',response);atomic_json(args.job.parent/'progress.json',response)
            (args.job.parent/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
