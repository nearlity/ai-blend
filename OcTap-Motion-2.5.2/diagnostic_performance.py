"""Small, media-free measurements for comparing real video jobs."""
from contextlib import contextmanager
import math
import os
from pathlib import Path
import platform
import sys
import time

try:
    from .storage import atomic_json, read_json
except ImportError:
    from storage import atomic_json, read_json


def _start():
    return time.time(), time.monotonic()


def _write(folder, stage, clock, ok, details=None):
    started, monotonic = clock
    path = Path(folder) / 'diagnostic-stages.json'
    event = dict(stage=stage, seconds=round(time.monotonic()-monotonic, 4),
                 started_at=started, ended_at=time.time(), ok=ok)
    if details:
        event.update(details)
    # Read CUDA counters only when the current worker has already created a
    # context. The diagnostic may also run in FFmpeg-only or Blender workers.
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        try:
            event['process_peak_allocated_mib'] = round(torch.cuda.max_memory_allocated()/2**20)
            event['process_peak_reserved_mib'] = round(torch.cuda.max_memory_reserved()/2**20)
        except (RuntimeError, OSError):
            pass
    try:
        events = read_json(path, [])
        if not isinstance(events, list):
            events = []
        atomic_json(path, [*events, event])
    except OSError:
        pass


class Timeline:
    """Wall-clock measurements for an existing worker task directory."""

    def __init__(self, folder):
        self.folder = folder
        self.clock = _start()

    def lap(self, stage):
        _write(self.folder, stage, self.clock, True)
        self.clock = _start()

    def measure(self, stage):
        return measured(self.folder, stage)


@contextmanager
def measured(folder, stage):
    """Record worker wall time, including failures, without affecting the result."""
    clock = _start()
    ok = False
    details = {}
    try:
        yield details
        ok = True
    finally:
        _write(folder, stage, clock, ok, details)


def machine():
    try:
        from . import compute_devices
    except ImportError:
        import compute_devices
    info = dict(os=platform.system(), os_release=platform.release(), os_build=platform.version(),
                architecture=platform.machine(), cpu=platform.processor(), logical_cpus=os.cpu_count(),
                blender_python=sys.version.split()[0])
    if os.name == 'nt':
        import ctypes
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                info['cpu'] = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
            memory_kb = ctypes.c_ulonglong()
            if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(memory_kb)):
                info['installed_ram_mib'] = memory_kb.value // 1024
        except (OSError, AttributeError):
            pass
    info['nvidia_gpus_at_export'] = [{k: d[k] for k in ('name', 'memory', 'driver')}
                                     for d in compute_devices.refresh()]
    return info


def _record(folder, name, default):
    target = folder / name
    if target.is_symlink() or target.resolve().parent != folder:
        return default
    value = read_json(target, default)
    return value if isinstance(value, type(default)) else default


def _select(value, fields):
    return {k: value[k] for k in fields if k in value}


def _seconds(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _stages(folder):
    return [_select(e, ('stage', 'seconds', 'ok', 'started_at', 'ended_at',
                        'process_peak_allocated_mib', 'process_peak_reserved_mib'))
            for e in _record(folder, 'diagnostic-stages.json', [])
            if isinstance(e, dict) and _seconds(e.get('seconds'))]


def _run(result):
    meta = result.get('metadata') or {}
    row = _select(result, ('person_id', 'run', 'first', 'end'))
    row.update(_select(meta, ('n_frames', 'body_cache_hit', 'rig_cache_hit', 'motion_asset_cache_hit',
                              'elapsed_seconds', 'body_seconds', 'retarget_seconds')))
    row['timings_seconds'] = {k: v for k, v in (meta.get('timings') or {}).items() if _seconds(v)}
    row['body_execution'] = _select(meta.get('execution') or {},
        ('device', 'cuda_index', 'cuda_name', 'compute_capability', 'torch_version', 'cuda_version',
         'onnxruntime_version', 'python_version', 'pose_providers'))
    row['execution_evidence'] = ('cached_body_provenance' if meta.get('body_cache_hit') else
                                 'worker_record' if row['body_execution'] else 'unavailable')
    return row


def _work(folder):
    people = _record(folder, 'people-result.json', {})
    original = _record(folder, 'people-original.json', {})
    # Composition may merge short runs and rewrite people-result. The pre-merge
    # body worker records include the cost of generating those segments.
    generated = original or people
    results = generated.get('results') or []
    if not results and not generated:
        result = _record(folder, 'result.json', {})
        results = [result] if result.get('metadata') else []
    evidence = _record(folder, 'people-focus.json', {})
    tracks = _record(folder, 'people.json', {}).get('tracks')
    work = dict(runs=[_run(r) for r in results if isinstance(r, dict)],
                detected_tracks=len(tracks) if isinstance(tracks,list) else None,
                composed_runs=len(people['results']) if isinstance(people.get('results'),list) else None,
                failed_runs=len(people.get('failures') or []),
                initial_failures=len(_record(folder, 'people-first-attempt.json', {}).get('failures') or []),
                no_people=(folder / 'no-people.json').is_file(),
                selected_people=evidence.get('selected_ids'), stages=_stages(folder))
    # Older workers only have file timestamps. Keep the actual stamps so the
    # recipient can tell estimates from measured child processes or restored files.
    files = ('job.json','input.mp4','people.json','people-first-attempt.json','people-result.json',
             'result.json','da3-raw.npz','no-people.json')
    work['artifact_mtime_unix'] = {}
    for name in files:
        path = folder / name
        if path.is_file() and not path.is_symlink():
            work['artifact_mtime_unix'][name] = round(path.stat().st_mtime, 3)
    return work


def video_report(folder, job, shots):
    manifest = _record(folder, 'shots.json', {})
    report = dict(source=_select(manifest, ('source_sha256', 'width', 'height', 'fps', 'frames', 'duration')),
                  settings=_select(job, ('motion_profile', 'people_focus', 'block_model', 'analyze_shots',
                      'include_blockout', 'enhanced_blockout', 'character_model', 'people_operation',
                      'retake_shot', 'device', 'start_seconds', 'end_seconds', 'detect_hands')),
                  stages=_stages(folder), shots=[])
    report['settings']['gpu_selection'] = 'automatic' if job.get('video_gpu') == 'AUTO' else (
        'manual' if job.get('video_gpu') else 'unrecorded')
    clock = _record(folder, 'diagnostic-job-clock.json', {})
    report['job_clock'] = _select(clock, ('launch_to_worker_return_seconds', 'blender_callback_seconds',
        'launch_to_callback_end_seconds', 'callback_error', 'blender_version'))
    segments = {str(s.get('id')): s for s in manifest.get('shots', []) if isinstance(s, dict)}
    # Keep expected shots visible even if an interrupted job never created their folders.
    observed = {str(int(p.name[5:])): p for p in shots}
    for key in dict.fromkeys([*segments, *observed]):
        if job.get('retake_shot') and str(job['retake_shot']) != key:
            continue
        part = observed.get(key)
        shot = dict(id=key, recorded=part is not None)
        shot.update(_select(segments.get(key, {}), ('first', 'end', 'start_seconds', 'end_seconds')))
        if part:
            shot.update(_work(part))
        report['shots'].append(shot)
    if not report['shots']:
        report['single_video'] = _work(folder)
        meta = _record(folder, 'result.json', {}).get('metadata') or {}
        report['source'].update(_select(meta, ('source_sha256',)))
    rows = [r for group in [*report['shots'], report.get('single_video', {})] for r in group.get('runs', [])]
    known = [r['body_cache_hit'] for r in rows if isinstance(r.get('body_cache_hit'), bool)]
    report['totals'] = dict(runs=len(rows), body_cache_hits=sum(known), body_cache_misses=len(known)-sum(known),
                            body_cache_unknown=len(rows)-len(known))
    for field in ('elapsed_seconds', 'body_seconds', 'retarget_seconds'):
        values = [r[field] for r in rows if _seconds(r.get(field))]
        if values:
            report['totals']['sum_run_' + field] = round(sum(values), 4)
    created = job.get('created_at')
    result_path = folder / 'result.json'
    if _seconds(created) and result_path.is_file():
        span = result_path.stat().st_mtime - created
        if _seconds(span):
            report['created_to_result_file_seconds_estimate'] = round(span, 3)
    report['interpretation'] = ('stages 是各阶段墙钟时间，父子阶段有包含关系。人物耗时可以包含准备和读写。'
        '文件时间估算会受复制或恢复影响。缓存命中的设备记录属于建立缓存时的执行。'
        'pose_providers 是姿态会话注册的提供程序，不表示所有算子都在 GPU 上运行。缺少字段表示该版本或阶段无记录。')
    return report
