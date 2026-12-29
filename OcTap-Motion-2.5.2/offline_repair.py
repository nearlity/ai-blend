"""Recheck installed video and hand runtimes and recover from trusted local resources."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from . import compute_devices, hand_runtime, offline_install, offline_packages, prerequisites, previs_path_check, resource_manager, runtime, version_guard
    from .storage import atomic_json, data_root, read_json
except ImportError:
    import compute_devices, hand_runtime, offline_install, offline_packages, prerequisites, previs_path_check, resource_manager, runtime, version_guard
    from storage import atomic_json, data_root, read_json


ERRORS = (OSError, ValueError, RuntimeError)


def next_step(error, feature, *, vc_missing=False):
    detail = str(error).casefold()
    if "no module named 'ort_compat'" in detail:
        return 'manual', '请确认后台 Python 能读取插件目录中的 ort_compat.py，再点「检测并修复」。'
    if 'dxcore' in detail or '10 号' in detail or '10_旧版windows' in detail:
        return 'compat', '在资源管理中安装或修复 10_旧版Windows视频兼容.zip，再点「检测并修复」。'
    issue = compute_devices.runtime_issue(error)
    if issue and issue['code'] != 'cuda_provider_unavailable':
        return 'manual', issue['message']
    if isinstance(error, PermissionError) or any(s in detail for s in ('winerror 5]', 'winerror 5）', 'winerror 32', 'winerror 33', '拒绝访问', 'permission denied', 'access is denied')):
        return 'manual', '关闭占用资源目录的程序，确认当前用户有写入权限，再点「检测并修复」。'
    if isinstance(error, runtime.RuntimeBusyError) or ('占用' in detail and '请等待' in detail):
        return 'manual', '等待其他 Blender 任务完成，再点「检测并修复」。'
    if '空间不足' in detail:
        return 'manual', '释放资源目录所在磁盘的空间，或选择有足够空间的资源目录，再试一次。'
    if '超时' in detail or 'timed out' in detail:
        return 'manual', '关闭占用显卡的程序，重新检查一次。如果仍超时，请导出诊断日志。'
    if vc_missing or any(s in detail for s in ('vcruntime140', 'msvcp140', '0xc0000135', 'c++ 运行库')):
        return 'manual', '在资源目录中安装 05_Setup.zip 提供的微软 C++ x64 运行库，完成后再点「检测并修复」。'
    if (isinstance(error, FileNotFoundError) or issue
            or any(s in detail for s in ('no module named', 'modulenotfounderror', 'dll load failed',
                                        '环境文件不完整', '无法启动 ai python', 'no python at', 'cannot find python'))):
        return 'resource', f'在资源管理中选择完整的 {offline_packages.BASE_BUNDLES[feature]}，或连接已解压的对应资源，再检查一次。'
    return 'manual', '在资源管理中校验该组件的文件，再点「检测并修复」。如果仍失败，请导出诊断日志。'


def _sources(session):
    source = session.get('source')
    root = session.get('root')
    if source:
        path = Path(source)
        yield path
        if path.suffix.lower() == '.zip':
            yield path.parent
    if root:
        yield Path(root)


def _find_local(session, feature, version):
    seen = set()
    errors = []
    for source in _sources(session):
        source = offline_packages.no_links(source)
        if source in seen or source == Path(source.anchor) or not source.exists():
            continue
        seen.add(source)
        found = offline_packages.scan(source, version, features=[feature])
        if found['errors']:
            errors.extend(row['file'] + '：' + row['reason'] for row in found['errors'])
            continue
        expanded = found['expanded'].get(feature)
        archive = found['packages'].get(feature)
        if expanded or archive:
            return expanded, archive
        errors.extend(row['file'] + '：' + row['reason'] for row in found['unsupported'])
    if errors:
        raise ValueError(errors[0])
    return None, None


def _local_copy(session, feature, version, current, folder, cancelled, progress):
    expanded, package = _find_local(session, feature, version)

    def matches(candidate, target):
        return offline_install.reusable(candidate, target, cancelled, lambda name: progress('校验本地资源 · ' + name))

    if expanded:
        target = Path(expanded['path'])
        if target != current and matches(expanded, target):
            offline_install.validate_layout(feature, target)
            return target, expanded
    if not package:
        return None
    if current and current.is_dir() and matches(package, current):
        return None
    root = offline_packages.no_links(session['root']) if session.get('root') else None
    if not root or root == Path(root.anchor):
        raise ValueError('缺少资源安装目录，请在设置中选择资源目录。')
    target = offline_install.install_destination(root, package, matches)
    if target.is_dir():
        offline_install.validate_layout(feature, target)
        return target, package
    staging = offline_install.offline_staging
    def update(message, count):
        progress(offline_packages.FEATURES[feature][0]+' · '+message)
    resumed = staging.recover(root, package, cancelled, update)
    if resumed is None and offline_packages.free_bytes(root) < offline_packages.required_bytes([package], root):
        raise ValueError('安装目录空间不足。')
    staging.install(root,package,target,resumed,offline_install.validate_layout,cancelled,update)
    offline_install.validate_layout(feature,target)
    return target, package


def _check(feature, target, folder, cancelled):
    if feature == 'video':
        py = target / ('runtime/Scripts/python.exe' if sys.platform == 'win32' else 'runtime/bin/python')
    else:
        py = hand_runtime.python_path(target)
    if not py.is_file():
        raise FileNotFoundError('找不到该组件的 Python：' + str(py))
    if feature == 'hands' and not (target / 'models/checkpoints' / hand_runtime.HAND_MODEL_RELATIVE).is_file():
        raise FileNotFoundError('找不到手指识别模型。')
    if feature == 'video':
        for name, size, _ in runtime.PUBLIC_MODELS[:4]:
            model = target / 'models/checkpoints' / name
            if not model.is_file() or model.stat().st_size != size:
                raise FileNotFoundError('视频模型缺失或大小不符：' + name)
    return offline_install.probe(feature, target, folder, cancelled)


def _component(feature, root, job, folder, cancelled, progress):
    name = offline_packages.FEATURES[feature][0]
    row = {'feature': feature, 'name': name}
    progress('正在检查 ' + name)
    try:
        _check(feature, root, folder, cancelled)
        return dict(row, state='passed', detail='运行检查通过。')
    except InterruptedError:
        raise
    except ERRORS as original:
        error = original
        action, _ = next_step(error, feature)
        vc_missing = (action == 'resource' and 'dll' in str(error).casefold()
                      and prerequisites.snapshot()['state'] == 'missing')
        action, guidance = next_step(error, feature, vc_missing=vc_missing)
        if action in ('compat', 'resource'):
            recovering_compat = action == 'compat'
            repair_feature = 'ort_compat' if recovering_compat else feature
            try:
                if recovering_compat:
                    registered = (read_json(data_root() / 'runtime-config.json', {}) or {}).get('ort_compat_root')
                    current = Path(registered).resolve() if registered else None
                else:
                    current = root
                recovered = _local_copy(job['install_session'], repair_feature, job['plugin_version'],
                                        current, folder, cancelled, progress)
                if recovered is not None:
                    replacement, package = recovered
                    if recovering_compat:
                        resource_manager.remember(package, replacement)
                        offline_install.activate(repair_feature, replacement)
                        _check(feature, root, folder, cancelled)
                    else:
                        lease = (runtime.exclusive_runtime('offline-repair-recheck', root=replacement)
                                 if replacement != runtime.runtime_root() else nullcontext())
                        with lease:
                            _check(feature, replacement, folder, cancelled)
                            resource_manager.remember(package, replacement)
                            offline_install.activate(feature, replacement, preserve_video_paths=feature == 'video')
                    return dict(row, state='repaired', detail='已从本地配套资源恢复，复查通过。')
            except InterruptedError:
                raise
            except ERRORS as repair_error:
                _, repair_step = next_step(repair_error, feature)
                return dict(row, state='failed', detail=str(error), repair_error=str(repair_error), next_step=repair_step)
        return dict(row, state='failed', detail=str(error), next_step=guidance)


def run(job_path):
    folder = Path(job_path).parent
    job = read_json(job_path, {}) or {}
    session = job['install_session']
    checks = [{'name': '预演脚本', 'state': 'passed', 'detail': '脚本已通过校验。'}]
    cancelled = lambda: (folder / 'cancel').exists() or (folder / 'cancel.request').exists()
    last_update = 0.0

    def progress(message):
        nonlocal last_update
        if cancelled():
            raise InterruptedError('已取消检测。')
        now = time.monotonic()
        if now - last_update >= .25:
            atomic_json(folder / 'progress.json', dict(message=message, progress_known=False))
            last_update = now

    try:
        version_guard.validate(job)
        with runtime.exclusive_runtime('offline-repair', root=data_root() / 'offline-lock'):
            with runtime.exclusive_runtime('offline-repair'):
                video = _component('video', runtime.runtime_root(), job, folder, cancelled, progress)
                checks.append(video)
                if ('hands' in session.get('components', {}) or hand_runtime.python_path().is_file()
                        or hand_runtime.model_path().is_file()):
                    checks.append(_component('hands', hand_runtime.root(), job, folder, cancelled, progress))
                python = runtime.runtime_python()
                if python.is_file():
                    progress('正在检查后台路径访问')
                    try:
                        worker = Path(__file__).resolve().with_name('previs_worker.py')
                        previs_path_check.verify_paths(python, worker, Path(job_path))
                    except InterruptedError:
                        raise
                    except ERRORS as exc:
                        checks.append(dict(name='后台路径访问', state='failed', detail=str(exc),
                                           next_step='处理提示中的路径后，再点「检测并修复」。'))
                    else:
                        checks.append(dict(name='后台路径访问', state='passed', detail='后台可读取预演脚本并读写任务目录。'))
        failed = sum(row['state'] == 'failed' for row in checks)
        message = f'检测完成，{failed} 项需处理' if failed else '检测通过，可以重新点击生成。'
        result = dict(ok=True, state='complete', message=message, checks=checks)
    except InterruptedError:
        result = dict(ok=False, state='cancelled', message='已取消检测', checks=checks)
    except ERRORS as exc:
        _, guidance = next_step(exc, 'video')
        checks.append(dict(name='资源检测', state='failed', detail=str(exc), next_step=guidance))
        result = dict(ok=False, state='failed', message='资源检测未完成，请查看详情', checks=checks)
    atomic_json(folder / 'result.json', result)
    return 0 if result['ok'] else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    try:
        return run(args.job)
    except Exception as exc:
        traceback.print_exc()
        atomic_json(Path(args.job).parent / 'result.json', dict(ok=False, state='failed', message=str(exc)))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
