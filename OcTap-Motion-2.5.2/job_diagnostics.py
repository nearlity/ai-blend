"""Select relevant generation and failure records and export a local diagnostic ZIP."""
import json
import math
import statistics
import time
import uuid
from itertools import chain
import os
from pathlib import Path
import re
import tempfile
import zipfile

try:
    from . import diagnostic_performance as performance
except ImportError:
    import diagnostic_performance as performance


_ASSISTANT_TOOLS = {
    'motion_measure_scene_geometry', 'motion_measure_depth_order', 'motion_measure_animation_window',
    'motion_align_scene_object', 'motion_register_scene_asset','motion_shift_scene_depth',
    'motion_review_missing_people', 'motion_recover_person', 'motion_adjust_animation_window',
    'motion_start_white_previs', 'motion_review_previs', 'motion_compare_frames',
    'motion_retake_shot', 'motion_adjust_screen_pose', 'motion_adjust_animation',
    'motion_review_props','motion_preview_prop_refine','motion_refine_with_motion_bricks',
    'motion_adjust_camera', 'motion_simplify_keyframes', 'motion_build_screen_parts', 'motion_extend_actor_visibility',
    'motion_set_cast_color', 'motion_match_cast_color', 'motion_build_blockout', 'motion_update_blockout',
    'motion_find_set_parts','motion_place_set_part','motion_replace_set_part','motion_build_scene_meshes',
    'motion_register_scene_views','motion_edit_scene_objects',
    'motion_preview_result', 'motion_apply_preview', 'motion_discard_preview',
}
_AUDIT_INSTANCE = uuid.uuid4().hex


def assistant_activity(name, args, result, failed=False):
    """Keep only the operation, its scope and measured checks. Never store the request body."""
    entry = dict(time_unix=round(time.time(), 3), tool=name, success=not failed)
    spec = args.get('spec')
    if isinstance(spec, dict):
        for key in ('first', 'last'):
            if type(spec.get(key)) is int:
                entry[key] = spec[key]
    if args.get('kind') in ('previs','animation','camera','screen_parts','actor_range','cast_color','blockout','scene_restore','recovered_person'):
        entry['kind'] = args['kind']
    preview = result.get('preview_id') or args.get('preview_id')
    if isinstance(preview, str) and re.fullmatch(r'[a-f0-9]{32}', preview):
        entry['preview_id'] = preview
    if not failed:
        if name == 'motion_find_set_parts':
            entry['matching_library_parts'] = len(result.get('parts', ()))
        if name in ('motion_place_set_part','motion_replace_set_part'):
            part = result.get('part_id') or args.get('part_id')
            if isinstance(part,str) and re.fullmatch(r'[a-z0-9_]+\.[a-z0-9_]+',part):
                entry['library_part'] = part
        if name in ('motion_place_set_part','motion_build_scene_meshes'):
            entry['existing'] = result.get('status') == 'existing'
            entry['assigned_view_count'] = len(result.get('views',result.get('visible_shots',())))
    if name == 'motion_compare_frames' and not failed:
        entry['frames'] = [r['frame'] for r in result.get('frames', ()) if isinstance(r,dict) and type(r.get('frame')) is int][:6]
        entry['with_reference'] = bool(args.get('reference_video'))
    checks = result.get('checks')
    if isinstance(checks, dict):
        errors = [r['residual_px'] for r in checks.get('targets', ()) if isinstance(r, dict)
                  and type(r.get('residual_px')) in (float, int) and math.isfinite(r['residual_px'])]
        if errors:
            entry['target_count'] = len(errors)
            entry['median_residual_px'] = round(statistics.median(errors), 2)
    return entry


def record_assistant(jobs, folder, name, args, result, failed=False):
    if not folder or name not in _ASSISTANT_TOOLS:
        return
    jobs = Path(jobs).resolve()
    folder = Path(folder).resolve()
    if folder.parent != jobs or not (folder/'job.json').is_file():
        return
    path = folder / ('assistant-' + _AUDIT_INSTANCE + '.jsonl')
    if path.is_symlink():
        return
    # Each Blender process owns its file. Preserve the latest complete records in long sessions.
    if path.is_file() and path.stat().st_size > 65536:
        with path.open('rb') as stream:
            stream.seek(-32768, os.SEEK_END)
            stream.readline()
            tail = stream.read()
        replacement = path.with_suffix('.tmp')
        replacement.write_bytes(tail)
        os.replace(replacement, path)
    row = assistant_activity(name, args, result, failed)
    with path.open('ab') as stream:
        stream.write((json.dumps(row, ensure_ascii=True)+'\n').encode('utf8'))


def _assistant_report(folder):
    files = [p for p in folder.glob('assistant-*.jsonl')
             if re.fullmatch(r'assistant-[a-f0-9]{32}\.jsonl', p.name) and p.is_file() and not p.is_symlink()]
    rows = []
    for p in sorted(files, key=lambda x: x.stat().st_mtime, reverse=True)[:8]:
        with p.open('rb') as stream:
            stream.seek(max(0, p.stat().st_size-65536))
            for line in stream:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if isinstance(row, dict) and row.get('tool') in _ASSISTANT_TOOLS and type(row.get('time_unix')) in (int,float):
                    rows.append(row)
    return sorted(rows, key=lambda row: row['time_unix'])[-256:]


def _history(jobs):
    if jobs.is_dir():
        for path in sorted(jobs.iterdir(), reverse=True):
            if path.resolve() == path and (path / 'job.json').is_file():
                yield path


def _job(jobs, job_id):
    if not job_id or Path(job_id).name != job_id:
        return None
    path = jobs / job_id
    return path if path.resolve() == path and (path/'job.json').is_file() else None


def find_job(jobs, current='', *, exact=False):
    jobs = Path(jobs).resolve()
    active = _job(jobs, current)
    if active and (exact or _failed(active) or performance._record(active,'result.json',{}).get('recovery_notice')):
        return active
    if exact:
        raise ValueError('选定的任务记录已移除')
    if jobs.is_dir():
        # A subsequent successful resource check also occupies the active ID.
        for path in _history(jobs):
            if _failed(path):
                return path
    if active:
        return active
    raise ValueError('没有可导出的任务日志')


def select_jobs(jobs, *, current='', source='', project='', requested=''):
    jobs = Path(jobs).resolve()
    active = _job(jobs, current)
    exact = find_job(jobs, requested, exact=True) if requested else None
    video = analysis = failure = None
    media_key = os.path.normcase(os.path.normpath(source)) if source else ''
    project_job = _job(jobs, project)
    fallback = None
    seen = set()
    for path in chain((active, project_job), _history(jobs)):
        if path is None or path in seen:
            continue
        seen.add(path)
        job = performance._record(path, 'job.json', {})
        if not job:
            continue
        if fallback is None:
            fallback = path
        if failure is None:
            result = performance._record(path, 'result.json', {})
            if _failed(path, result) or result.get('recovery_notice'):
                failure = path
        if video is None and job.get('kind')=='video':
            key = os.path.normcase(os.path.normpath(job['input'])) if job.get('input') else ''
            if not media_key or key == media_key:
                # A cut/track analysis against the same input can follow a full preview.
                analysis_only = (job.get('shot_input_key') and 'motion_profile' not in job
                                 or job.get('people_operation')=='analyze')
                if not analysis_only:
                    video = path
                elif analysis is None:
                    analysis = path
        if video and failure:
            break
    active_render = active if active and performance._record(active, 'job.json', {}).get('kind') == 'render' else None
    primary = exact or active_render or video or analysis or failure or active or fallback
    secondary = next((p for p in (video or analysis, failure) if p and p != primary), None)
    selection = dict(selected_source=Path(source).name if source else None, video_job=video.name if video else None,
                     analysis_job=analysis.name if analysis else None,
                     failed_or_recovered_job=failure.name if failure else None,
                     primary_job=primary.name if primary else None, related_job=secondary.name if secondary else None)
    if project_job:
        selection['displayed_previs_job'] = project_job.name
    if source and not video:
        selection['notice']='没有找到此素材的生成任务，所附其他任务不能用于判断此素材的生成耗时。'
    return primary, secondary, selection


def _failed(path, result=None):
    if result is None:
        result = performance._record(path, 'result.json', {})
    if result.get('state') in {'cancelled','canceled'}:
        return False
    return (result.get('ok') is False or result.get('state') in {'failed','error','interrupted'}
            or (path / 'error.txt').is_file() or (path / 'import_error.json').is_file())


def render_details(folder, *, job=None, result=None, progress=None):
    job = job if job is not None else performance._record(folder, 'job.json', {})
    result = result if result is not None else performance._record(folder, 'result.json', {})
    progress = progress if progress is not None else performance._record(folder, 'progress.json', {})
    stage = result.get('stage') or progress.get('stage') or '准备渲染'
    stage_labels = {'render': '渲染画面', 'compose': '合成对照视频', 'encode': '编码视频'}
    reference = job.get('reference') or {}
    return dict(stage=stage_labels.get(stage, stage), reason=result.get('reason') or result.get('message'),
                next_step=result.get('next_step'), returncode=result.get('returncode'),
                progress_message=progress.get('message'), mode=job.get('mode'),
                layout=reference.get('layout') or job.get('requested_layout'),
                requested_layout=job.get('requested_layout'), compare=reference.get('compare'),
                audio=reference.get('audio'), frame_start=job.get('start'), frame_end=job.get('end'))


def _write(archive, folder, prefix, addon_version, blender_version):
    folder = Path(folder).resolve()
    job = performance._record(folder, 'job.json', {})
    if not job:
        raise ValueError('任务记录已移除')
    result = performance._record(folder, 'result.json', {})
    progress = performance._record(folder, 'progress.json', {})
    source_path = job.get('input')
    if job.get('kind') == 'render' and isinstance(job.get('reference'), dict):
        source_path = job['reference'].get('path') or source_path
    source = Path(source_path) if isinstance(source_path, str) and source_path else None
    substitutions = [(str(folder), '<任务目录>')]
    if source and source.is_absolute():
        substitutions.append((str(source), '<素材>/' + source.name))
    if job.get('kind') == 'render' and isinstance(job.get('output'), str):
        output = Path(job['output'])
        if output.is_absolute():
            substitutions.append((str(output), '<输出>/' + output.name))
    if os.environ.get('USERPROFILE'):
        substitutions.append((os.environ['USERPROFILE'], '<用户目录>'))

    def clean(text):
        for path, name in substitutions:
            for spelling in {path, path.replace('\\','/'), path.replace('/','\\')}:
                text = re.sub(re.escape(spelling), lambda _: name, text, flags=re.I)
        text = re.sub(r'(?im)(\b(?:authorization|proxy-authorization|set-cookie|cookie)\b["\x27]?\s*[:=]\s*)[^\r\n]*',r'\1[redacted]',text)
        text = re.sub(r'(?i)\b(Bearer\s+)[^\s"\x27,;]+', r'\1[redacted]', text)
        text = re.sub(r'(?i)(https?://)[^/\s@]+:[^/\s@]+@',r'\1[redacted]@',text)
        text = re.sub(r'(?i)\b(?:sk-[a-z0-9_-]{12,}|gh[pousr]_[a-z0-9]{12,})\b','[redacted]',text)
        return re.sub(r'(?i)((?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|secret|activation[_-]?code|authorization|cookie)\b["\x27]?\s*[:=]\s*["\x27]?)[^\s"\x27,;&]+', r'\1[redacted]', text)

    summary = dict(job_id=folder.name, addon_version=job.get('addon_version'), exporter_version=addon_version,
                   blender_version=blender_version, kind=job.get('kind'), source=source.name if source else None,
                   state=result.get('state') or progress.get('state'),
                   message=clean(str(result.get('message') or progress.get('message') or '')),
                   progress=progress.get('progress'), created_at_unix=job.get('created_at'))
    empty = result.get('empty_actor_shots')
    if isinstance(empty, list) and all(isinstance(i, str) and i.isdecimal() for i in empty):
        summary['empty_actor_shots'] = empty
    def write(name, value):
        archive.writestr(prefix+name, json.dumps(value, ensure_ascii=False, indent=2))

    def add_log(path):
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(folder):
            return
        with path.open('rb') as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, size - 65536))
            content = stream.read(65536).decode('utf-8', 'replace').replace('\x00', '')
        archive.writestr(prefix+path.relative_to(folder).as_posix(), clean(content))

    write('summary.json', summary)
    if job.get('kind') == 'render':
        details = render_details(folder, job=job, result=result, progress=progress)
        write('render.json', {key: clean(value) if isinstance(value, str) else value
                              for key, value in details.items() if value is not None})
    for name in ('error.txt', 'worker.log', 'process.log', 'gpu-diagnostic.json', 'import_error.json'):
        add_log(folder / name)
    if job.get('kind') == 'offline_repair':
        keys = ('feature', 'name', 'state', 'detail', 'repair_error', 'next_step')
        checks = [{key: clean(str(row[key])) for key in keys if key in row}
                  for row in result.get('checks', []) if isinstance(row, dict)]
        write('resource-checks.json', checks)
        for feature in ('video', 'hands'):
            add_log(folder / (feature + '-probe.log'))
    shots = sorted(p for p in folder.glob('shot-*') if re.fullmatch(r'shot-[0-9]+', p.name)
                   and p.is_dir() and p.resolve() == p)
    if job.get('kind')=='video':
        write('performance.json', performance.video_report(folder, job, shots))
        joint_review = performance._record(folder, 'joint-review.json', {})
        if joint_review.get('schema') == 1 and isinstance(joint_review.get('shots'), dict):
            write('joint-review.json', joint_review)
        events = _assistant_report(folder)
        if events:
            archive.writestr(prefix+'assistant-review.json', clean(json.dumps(dict(schema=1, events=events), ensure_ascii=False, indent=2)))
    for shot in shots:
        add_log(shot / 'error.txt')
        add_log(shot / 'process.log')
        no_people = performance._record(shot, 'no-people.json', {})
        if isinstance(no_people.get('reason'), str):
            write(shot.name + '/no-people.json', {'reason': clean(no_people['reason'])})
        retry = performance._record(shot, 'people-tracking-retry.json', {})
        confirmed, tracked = retry.get('cpu_confirmed_frames'), retry.get('tracked_frames')
        if (isinstance(confirmed, list) and len(confirmed) <= 3 and all(type(i) is int and i > 0 for i in confirmed)
                and type(tracked) is int and tracked >= 0):
            write(shot.name + '/people-tracking-retry.json',
                  {'cpu_confirmed_frames': confirmed, 'tracked_frames': tracked})
        for name, entry in [('people-result.json','people-errors.json'),('people-first-attempt.json','first-attempt-errors.json')]:
            failures = performance._record(shot, name, {}).get('failures') or []
            if failures:
                rows = [{key: row[key] for key in ('person_id','run','message') if key in row} for row in failures if isinstance(row,dict)]
                for row in rows:
                    if isinstance(row.get('message'), str):
                        row['message'] = clean(row['message'])
                write(shot.name + '/' + entry, rows)


def export(folder, destination, *, addon_version, blender_version, related=None, selection=None):
    destination = Path(destination)
    if destination.suffix.lower() != '.zip':
        raise ValueError('请选择 ZIP 文件')
    fd, temporary = tempfile.mkstemp(dir=destination.parent, suffix='.tmp')
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            info = dict(schema=2, host_at_export=performance.machine(), selection=selection or {},
                        exporter_version=addon_version, blender_version_at_export=blender_version)
            archive.writestr('collection.json', json.dumps(info, ensure_ascii=False, indent=2))
            if folder:
                _write(archive, folder, '', addon_version, blender_version)
            if related and related != folder:
                _write(archive, related, 'related/' + related.name + '/', addon_version, blender_version)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
