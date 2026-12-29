"""Owned text worker using the formal jobs protocol and shared AI runtime lease."""
from __future__ import annotations

from contextlib import ExitStack
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import time
import traceback


class Cancelled(Exception):
    pass


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, document):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def input_values(request):
    prompt = request.get('prompt', '').strip()
    if not prompt or len(prompt) > 2000:
        raise ValueError('请输入动作描述（最多 2000 字符）')
    duration = request.get('duration', 4.0)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 1 <= duration <= 10:
        raise ValueError('动作时长须为 1–10 秒')
    seed = request.get('seed', 42)
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError('种子须为 0–2147483647 的整数')
    return prompt, round(duration * 30), seed


def runtime_file(root, config, key):
    value = config.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError('测试环境缺少配置：' + key)
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError('测试环境文件不存在：' + str(path))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--request', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    process = None
    lock = None
    lock_acquired = False
    native_work = None
    native_copied = False
    state = output / 'progress.json'
    leases = ExitStack()

    def status(value, message, **fields):
        write_json(state, {'state': value, 'message': message,
                          'elapsed_s': round(time.monotonic() - started, 3), **fields})
        if value in ('cancelled', 'error'):
            write_json(output / 'result.json', {'ok': False,
                'state': 'cancelled' if value == 'cancelled' else 'failed', 'message': message})

    def cancelled():
        if any((output / name).exists() for name in ('cancel.request', 'cancel')):
            raise Cancelled()

    try:
        cancelled()
        request = read_json(args.request)
        from version_guard import validate
        validate(request)
        authored = request.get('authoring') is not None
        author_plan = None
        if authored:
            from text_authoring import plan
            author_plan = plan(request)
            prompt = ' → '.join(row['prompt'] for row in author_plan['segments'])
            frames, seed = author_plan['frames'], author_plan['seed']
        else:
            prompt, frames, seed = input_values(request)
        from text_runtime import inspect
        config, _paths = inspect(root)
        from runtime import exclusive_runtime
        leases.enter_context(exclusive_runtime('text', root=request['runtime_root']))
        executable = runtime_file(root, config, 'executable')
        model = runtime_file(root, config, 'motion_model')
        encoder = runtime_file(root, config, 'text_encoder')
        core_path = Path(__file__).resolve().parent
        if not (core_path / 'motion_asset.py').is_file():
            raise ValueError('请先启用 OcTap Motion 正式插件')
        # OS-held byte-range lock releases after a crash; stale lock files are harmless.
        import msvcrt
        lock = open(root / 'generation.lock', 'a+b')
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            lock_acquired = True
        except OSError as exc:
            lock.close()
            lock = None
            raise RuntimeError('另一个文字生成任务正在运行，请稍后重试') from exc
        cancelled()
        # The upstream Windows executable uses narrow argv/file APIs. Keep all
        # file arguments ASCII and relative to a Unicode-safe process cwd. Only
        # tiny request/result files are staged; model files stay in place.
        native_work = Path(tempfile.mkdtemp(prefix='.motion-native-',dir=root))
        def native_path(path):
            relative=os.path.relpath(path,root)
            if not relative.isascii():
                raise ValueError('文字环境内部的文件名需保留配套结构；安装总目录可以使用中文')
            return relative
        native = native_work / 'native'
        native.mkdir(exist_ok=True)
        prompt_file = native_work / 'prompt.txt'
        prompt_file.write_text(prompt, encoding='utf-8')
        command = [str(executable), native_path(model), native_path(encoder), native_path(prompt_file),
                   str(frames), '100', str(seed), native_path(native)]
        if authored:
            from text_runtime import authoring_executable
            from text_authoring import prepare
            executable = authoring_executable(root, config)
            author_plan = prepare(request, native_work)
            frames = author_plan['total_frames']
            command = [str(executable), native_path(model), native_path(encoder), native_path(native_work)]
        environment = os.environ.copy()
        for key in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV'):
            environment.pop(key, None)
        backend = config.get('backend', 'vulkan')
        if backend not in ('vulkan', 'cpu'):
            raise ValueError('测试后端须为 vulkan 或 cpu')
        environment.update(KIMODO_BACKEND=backend, KIMODO_THREADS='4', KIMODO_TEXT_LAYER_CHUNK='1',
                           KIMODO_TEXT_RESIDENT_LIMIT_MIB='1024',
                           KIMODO_PROFILE='1')
        environment['PATH'] = str(_paths['executable'].parent) + os.pathsep + str(executable.parent) + os.pathsep + environment.get('PATH', '')
        log_path = output / 'native.log'
        status('running', '正在加载模型并生成动作…', backend=backend)
        with log_path.open('wb') as log:
            process = subprocess.Popen(command, cwd=str(root), env=environment,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            write_json(output / 'process.json', {'pid': process.pid, 'command': command,
                                                'parent_pid': os.getpid(), 'started_unix': time.time()})
            while process.poll() is None:
                cancelled()
                if authored:
                    from text_authoring import native_progress
                    progress = native_progress(native_work)
                    if progress:
                        status('running', progress.pop('message'), **progress)
                else:
                    # Existing single-prompt native logs report real DDIM steps.
                    import re
                    with log_path.open('rb') as reader:
                        reader.seek(max(0, log_path.stat().st_size-2500))
                        indices = re.findall(rb'motion.diffusion_step index=(\d+)', reader.read())
                    if indices:
                        status('running', '正在生成动作', progress_known=True,
                               progress=max(0., min(1., (100-int(indices[-1]))/100)))
                if time.monotonic() - started > 1800:
                    raise TimeoutError('生成超过 30 分钟，已停止本次任务')
                time.sleep(.25)
            if process.returncode:
                tail = log_path.read_bytes()[-3500:].decode('utf-8', errors='replace')
                raise RuntimeError('原生生成失败，详见任务中的 native.log\n' + tail)
        cancelled()
        status('running', '正在转换动作…')
        shutil.copytree(native_work,output,dirs_exist_ok=True)
        native_copied=True
        native=output/'native'
        if authored:
            from text_authoring import preserve_prefix
            preserve_prefix(output, author_plan['prefix_frames'])
        from text_adapter import convert_kimodo
        result = convert_kimodo(native, output / 'motion', core_path=core_path,
                                skeleton_path=core_path / 'soma30_reference.json', prompt=prompt, seed=seed)
        motion_dir = Path(result)
        if motion_dir.is_file():
            motion_dir = motion_dir.parent
        cancelled()
        meta = read_json(motion_dir / 'motion.json')
        duration = frames/30.
        meta.setdefault('processing', {})['text_request'] = {'duration': duration, 'job_id': output.name}
        if authored:
            meta['processing']['kimodo_authoring'] = {
                'contract': 'octap-kimodo-author-v1', 'root_policy': author_plan['root_policy'],
                'segments': author_plan['segments'], 'prefix_frames': author_plan['prefix_frames'],
                'constraints': author_plan['constraints'], 'postprocess': False,
                'native_sha256': hashlib.sha256(executable.read_bytes()).hexdigest(),
                'input_key': request.get('input_key', '')}
        write_json(motion_dir / 'motion.json', meta)
        write_json(output / 'result.json', {
            'ok': True, 'state': 'complete', 'message': '已生成，点击预览',
            'duration': duration, 'prompt': prompt, 'frames': frames, 'fps': 30, 'seed': seed,
            'input_key': request.get('input_key', ''),
            'diffusion_steps': 100, 'backend': backend,
            'source_commit': config.get('source_commit', 'unknown'),
            'motion_path': str(motion_dir), 'model_sha256': config.get('motion_sha256', 'unknown'),
            'text_sha256': config.get('text_sha256', 'unknown'),
            'elapsed_s': round(time.monotonic() - started, 3)})
        status('done', '动作已生成', motion_path=str(motion_dir))
        return 0
    except Cancelled:
        status('cancelled', '已取消')
        return 2
    except Exception as exc:
        (output / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        status('error', str(exc)[:2500])
        return 1
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        if lock is not None:
            import msvcrt
            if lock_acquired:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            lock.close()
        if native_work is not None and native_work.exists():
            # Exact owned temporary directory, verified before recursive cleanup.
            owned=native_work.resolve()
            if owned.parent==root and owned.name.startswith('.motion-native-'):
                if not native_copied:shutil.copytree(owned,output,dirs_exist_ok=True)
                shutil.rmtree(owned)
        leases.close()


if __name__ == '__main__':
    raise SystemExit(main())
