"""Transactional clean export. This module only runs on a worker snapshot."""
import json
import mmap
import os
from pathlib import Path
import re
import subprocess
import tempfile

import bpy

from . import previs_clean_check as check
from . import previs_clean_data as data
from . import previs_clean_media as media
from .storage import atomic_json


def preflight(job):
    data.register_groups()
    check.check_preview()
    original_dir = Path(job['original_dir'])
    uses = check.source_uses(original_dir)
    if uses and job.get('include_source') is not True:
        raise ValueError('原片参与成片（' + '、'.join(uses) + '），请确认随附原片后再导出')
    return check.source_paths(original_dir), uses


def _scan(file, paths, jobs):
    # Read-only check of the uncompressed staging copy; never patch a .blend.
    needles = set(data.REQUIRED)
    needles.update(jobs)
    for path in paths:
        needles.update((str(path), path.as_posix(), json.dumps(str(path), ensure_ascii=False)[1:-1]))
    with file.open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        for s in needles:
            if s and raw.find(s.encode('utf-8')) >= 0:
                raise ValueError('交付副本仍含制作记录或原片路径，请检查保留数据：' + Path(s).name)


def _reopen(stage, before, project, assets, report):
    plan = stage / 'verify.json'
    atomic_json(plan, dict(before=str(before), project=str(project), assets=assets.name, renamed=report['renamed']))
    script = Path(__file__).with_name('previs_clean_verify.py')
    proc = subprocess.run([bpy.app.binary_path, '--background', '--factory-startup', '--offline-mode',
                           '--disable-autoexec', '--threads', '3', '--python-exit-code', '7', '--python',
                           str(script), '--', str(plan)], creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    result = stage / 'reopen.json'
    if not result.is_file():
        raise RuntimeError(f'独立复开进程未完成，退出码 {proc.returncode}')
    checked = json.loads(result.read_text('utf-8'))
    if proc.returncode != 0 or not checked.get('ok'):
        raise ValueError(checked.get('message', '未能独立复开交付工程'))
    report['verification'] = checked


def _publish(project, output, folder, assets):
    if os.path.lexists(output) or os.path.lexists(assets):
        raise FileExistsError('工程或同名资源目录已存在，请换一个名称')
    moved = []
    created = False
    try:
        if folder.exists():
            if os.name == 'nt':
                # On Windows rename cannot replace an existing directory.
                os.rename(folder, assets)
                moved.append((assets, folder))
            else:
                assets.mkdir()
                created = True
                for child in folder.iterdir():
                    dest = assets / child.name
                    os.rename(child, dest)
                    moved.append((dest, child))
        if os.name == 'nt':
            os.rename(project, output)
        else:
            os.link(project, output)
    except BaseException:
        for dest, src in reversed(moved):
            os.rename(dest, src)
        if created:
            assets.rmdir()
        raise


def export(job, job_file, checked, assets, media_type):
    output = Path(job['output'])
    if os.path.lexists(output) or os.path.lexists(assets):
        raise FileExistsError('工程或同名资源目录已存在，请换一个名称')
    bpy.context.preferences.filepaths.save_version = 0
    paths, uses = checked
    tokens = set()
    for scene in bpy.data.scenes:
        for val in (scene.get('octap_previs_result'), scene.get('octap_previs_prepared_job'),
                    scene.octap_motion.job_id, scene.octap_motion_shots.previs_job_id):
            tokens.update(re.findall(r'\d{8}_\d{6}_[a-fA-F0-9]{8,32}', str(val)))
    report = dict(source_uses=uses, removed=set(), protected=set(), retained_names=set(), retained_actions=set(),
                  discarded_actions=[], renamed=[])
    count = len(bpy.data.scenes)
    with tempfile.TemporaryDirectory(prefix='.octap-clean-', dir=output.parent) as temp:
        stage = Path(temp)
        private = stage / 'checks'
        private.mkdir()
        project, before = stage / output.name, private / 'before.blend'
        collector = media_type(stage / assets.name)

        def save(path, remap=False, compress=False):
            result = bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True, relative_remap=remap,
                                                 compress=compress, check_existing=False)
            if 'FINISHED' not in result:
                raise RuntimeError('交付副本写入失败')

        try:
            # Keep the post-IK baseline independent. Validation can scrub the
            # timeline without changing the unkeyed values to be delivered.
            save(before, remap=True)
            if not hasattr(bpy.data, 'file_path_foreach'):
                # Older VSE APIs resolve relative audio paths against the
                # current main file. Make this the temporary staging copy.
                if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(
                        filepath=str(project), relative_remap=True, check_existing=False):
                    raise RuntimeError('工程快照迁移失败')
            data.clean(report)
            media.gather(collector, paths, bool(uses))
            raw = private / 'scan.blend'
            save(raw)
            _scan(raw, paths, tokens)
            raw.unlink()
            save(project, compress=True)
        finally:
            bpy.ops.wm.read_factory_settings(use_empty=True)
        _reopen(private, before, project, assets, report)
        atomic_json(job_file.with_name('clean_audit.json'),
                    {k: sorted(v) if isinstance(v, set) else v for k, v in report.items()})
        _publish(project, output, collector.folder, assets)
    return dict(project_type='CLEAN', output=str(output), assets=str(assets) if assets.is_dir() else '',
                external_files=len(collector.sources), scene_count=count, warnings=[],
                frames_checked=report['verification']['frames_checked'])

