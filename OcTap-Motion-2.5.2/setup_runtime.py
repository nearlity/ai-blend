"""External, cancellable installer for the pinned CUDA worker runtime."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile

from runtime import (runtime_root, runtime_python, UPSTREAM_COMMIT, status,
                     exclusive_runtime, PUBLIC_MODELS, require_network, validation_context)
from storage import atomic_json, read_json, file_hash
from ort_compat import CompatibilityError

TORCH_VERSION = '2.7.1'
VISION_VERSION = '0.22.1'
GVHMR_VERSION = '1.6.1'
PUBLIC_WEIGHTS = PUBLIC_MODELS[:3]
RTMPOSE_URL = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
              'rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip')

PROBE_PREFIX = 'OCTAP_RUNTIME_PROBE='
# A positional output path is retained for scripts invoking the probe directly.
_PROBE_OUTPUT_CODE = f"""
if sys.argv[1] == '-':
    print('\\n{PROBE_PREFIX}' + json.dumps(result, ensure_ascii=True), flush=True)
else:
    Path(sys.argv[1]).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
"""

BODY_PROBE_CODE = """import json,sys,traceback
from pathlib import Path
result={'runtime_ready':False,'cuda':False,'gpu_executed':False}
try:
    sys.path.insert(0,sys.argv[2])
    from ort_compat import configure,CompatibilityError
    compat=configure(force=True)
    if compat:result['onnx_compat']=compat
    import torch,cv2,numpy,gvhmr,motion2mixamorig
    from gvhmr.inference.pipelines import GVHMRPipeline
    import onnxruntime as ort
    assert torch.__version__.split('+')[0] == '2.7.1', 'PyTorch 版本与离线包不匹配'
    assert gvhmr.__version__ == '1.6.1', '动作组件版本与离线包不匹配'
    if not torch.cuda.is_available():
        # is_available() suppresses the underlying CUDA initialization error.
        # Keep its actual diagnostic so memory, devices and driver faults differ.
        torch.cuda.init()
        raise RuntimeError('当前环境没有可用的 CUDA 设备')
    x=torch.arange(256,device='cuda',dtype=torch.float32).reshape(16,16)
    y=x@x.T
    torch.cuda.synchronize()
    assert bool(torch.isfinite(y).all()), 'CUDA 计算检查未通过'
    assert 'CUDAExecutionProvider' in ort.get_available_providers(), '姿态前处理 CUDA provider 不可用'
    result.update(runtime_ready=True,cuda=True,gpu_executed=True,
        device=torch.cuda.get_device_name(0),torch=torch.__version__,cuda_version=torch.version.cuda,
        compute_capability=list(torch.cuda.get_device_capability(0)),compiled_architectures=torch.cuda.get_arch_list(),
        gvhmr=gvhmr.__version__,onnx_version=ort.__version__,onnx_providers=ort.get_available_providers(),python=sys.version)
except Exception as exc:
    result['error']=type(exc).__name__+': '+str(exc)
    if 'CompatibilityError' in globals() and isinstance(exc,CompatibilityError):
        result['ort_compat_issue']=True
    traceback.print_exc()
""" + _PROBE_OUTPUT_CODE + "sys.exit(0 if result['runtime_ready'] else 1)"

HANDS_PROBE_CODE = """import json,sys,traceback
from pathlib import Path
result={'ready':False}
try:
    import mediapipe,cv2,numpy
    from mediapipe.tasks.python import vision
    assert mediapipe.__version__ == '0.10.21', '手指组件版本与离线包不匹配'
    result.update(ready=True,mediapipe=mediapipe.__version__,numpy=numpy.__version__,
                  opencv=cv2.__version__,device='CPU',python=sys.version)
except Exception as exc:
    result['error']=type(exc).__name__+': '+str(exc)
    traceback.print_exc()
""" + _PROBE_OUTPUT_CODE + "sys.exit(0 if result['ready'] else 1)"


def save_probe_result(log_path, output, returncode, *, start=0):
    """Read only this invocation's stdout record from the parent-opened log."""
    prefix = PROBE_PREFIX.encode('ascii')
    with log_path.open('rb') as log:
        log.seek(start)
        for line in log:
            if line.startswith(prefix):
                try:
                    report = json.loads(line[len(prefix):].decode('ascii'))
                except (UnicodeError, ValueError):
                    break
                if isinstance(report, dict):
                    atomic_json(output, report)
                    return report
                break
    raise RuntimeError(f'后台 Python 未返回有效检查结果（退出码 {returncode}），请查看 {log_path}')


def externally_managed(python):
    """Recognize the standalone Python bundled by uv, without executing it."""
    parent = Path(python).parent
    return any(path.is_file() for path in (
        parent / 'Lib/EXTERNALLY-MANAGED',
        parent.parent / 'Lib/EXTERNALLY-MANAGED',
        *parent.parent.glob('lib/python*/EXTERNALLY-MANAGED')))


class Installer:
    def __init__(self, job_path):
        self.job_path = Path(job_path)
        self.job = read_json(self.job_path, {}) or {}
        self.directory = self.job_path.parent
        self.directory.mkdir(parents=True, exist_ok=True)
        self.root = runtime_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ)
        for name in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV'):
            self.env.pop(name, None)
        self.env.update({'UV_CACHE_DIR': str(self.root / 'download-cache'),
                         'HF_HOME': str(self.root / 'download-cache/huggingface'),
                         'TORCH_HOME': str(self.root / 'models/torch'),
                         'GVHMR_CHECKPOINTS': str(self.root / 'models/checkpoints'),
                         'GVHMR_BODY_MODELS': str(self.root / 'models'),
                         'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1',
                         'TMP': str(self.root / 'tmp'), 'TEMP': str(self.root / 'tmp')})
        (self.root / 'tmp').mkdir(exist_ok=True)

    def cancelled(self):
        return (self.directory / 'cancel').exists() or (self.directory / 'cancel.request').exists()

    def progress(self, stage, message, progress=None, state='running'):
        if self.cancelled():
            raise InterruptedError('用户取消环境准备。')
        atomic_json(self.directory / 'progress.json', {'state': state, 'stage': stage,
                    'message': message, 'progress': progress, 'updated': time.time()})

    def command(self, command, stage, message, cwd=None, *, network_required=True, probe_output=None):
        if network_required:
            require_network(self.job.get('network_allowed'))
        self.progress(stage, message)
        log_path = self.directory / 'setup.log'
        with log_path.open('a', encoding='utf-8') as log:
            log.write('\n' + repr(command) + '\n')
            log.flush()
            start = log.tell()
            process = subprocess.Popen(command, cwd=cwd or self.root, env=self.env, stdout=log,
                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            while process.poll() is None:
                if self.cancelled():
                    if os.name == 'nt':
                        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            cwd=self.root,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    else:
                        process.terminate()
                    process.wait()
                    raise InterruptedError('用户取消环境准备。')
                time.sleep(.25)
        if probe_output is not None:
            save_probe_result(log_path, probe_output, process.returncode, start=start)
        if process.returncode:
            raise RuntimeError(f'{message}失败，请查看 setup.log（退出码 {process.returncode}）。')

    def probe(self):
        """Check this computer using the existing Python; never install or download."""
        py = runtime_python()
        target = self.root / 'runtime-status.json'
        # Invalidate before running: cancellation, DLL crashes or an interrupted
        # process must not leave an earlier computer's successful check enabled.
        atomic_json(target, {'runtime_ready': False, 'cuda': False,
                            'gpu_executed': False, 'message': '正在检查本机 AI 环境'})
        output = self.directory / 'body-probe.json'
        output.unlink(missing_ok=True)
        try:
            if not py.is_file():
                raise RuntimeError('未找到 AI Python，请选择完整的 AI 离线包目录。')
            try:
                self.command([str(py), '-I', '-B', '-c', BODY_PROBE_CODE, '-', str(Path(__file__).resolve().parent)],
                             'check', '检查本机 CUDA 和动作组件', network_required=False, probe_output=output)
            except RuntimeError as exc:
                report = read_json(output, {}) or {}
                detail = report.get('error')
                if report.get('ort_compat_issue'):raise CompatibilityError(detail) from exc
                raise RuntimeError(f'本机 AI 检查失败：{detail}' if detail else str(exc)) from exc
            report = read_json(output, {}) or {}
            if not (report.get('runtime_ready') is True and report.get('cuda') is True
                    and report.get('gpu_executed') is True):
                raise RuntimeError('本机 AI 检查未返回有效结果，请查看 setup.log。')
            report.update(validation=validation_context(py), upstream_commit=UPSTREAM_COMMIT,
                          checked_at=time.time(), message='本机 AI 环境已就绪')
            atomic_json(target, report)
            return report
        except Exception as exc:
            from compute_devices import record_device_issue, runtime_issue
            failure = {'runtime_ready': False, 'cuda': False, 'gpu_executed': False,
                       'message': str(exc), 'checked_at': time.time()}
            issue = runtime_issue(exc)
            if issue:
                record_device_issue(self.directory, issue)
                failure.update(message=issue['message'], device_issue=issue, detail=str(exc))
                if issue['code'].startswith('cuda_driver_'):
                    failure.update(driver_hint=issue['message'], validation=validation_context(py))
            atomic_json(target, failure)
            if issue and not isinstance(exc,CompatibilityError):
                raise RuntimeError(issue['message']) from exc
            raise

    def install(self):
        py = runtime_python()
        if py.is_file():
            try:
                self.probe()
            except (InterruptedError,CompatibilityError):
                raise
            except RuntimeError as exc:
                if externally_managed(py):
                    raise RuntimeError(f'{exc} 离线包未被修改。可在资源管理中校验文件，再重新检查运行环境。') from exc
            else:
                self.progress('environment', '已复用现有 AI 环境')
                return
        require_network(self.job.get('network_allowed'))
        uv = shutil.which('uv')
        if not uv:
            self.command([sys.executable, '-m', 'pip', 'install', 'uv==0.8.22'], 'bootstrap', '准备环境工具')
            uv_command = [sys.executable, '-m', 'uv']
        else:
            uv_command = [uv]
        if not py.exists():
            self.command(uv_command + ['venv', '--python', '3.11', '--seed', str(self.root / 'runtime')],
                         'python', '准备 Python 3.11')
        pip = uv_command + ['pip', 'install', '--python', str(py)]
        self.command(pip + [f'torch=={TORCH_VERSION}', f'torchvision=={VISION_VERSION}',
                            '--index-url', 'https://download.pytorch.org/whl/cu128'], 'cuda', '安装 CUDA 计算环境')
        self.command(pip + ['numpy==1.26.4', 'setuptools==75.8.2', 'wheel==0.45.1', 'pip==25.1.1'],
                     'dependencies', '准备模型依赖')
        self.command(pip + ['--no-build-isolation', 'chumpy==0.70'], 'dependencies', '安装模型兼容依赖')
        constraints = self.root / 'constraints.txt'
        constraints.write_text('torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\nnumpy==1.26.4\n'
                               'setuptools==75.8.2\nopencv-python==4.11.0.86\n', encoding='utf-8')
        # The upstream preproc extra includes unused cython-bbox, which requires a
        # C++ compiler on Windows. This static-camera route uses Ultralytics' tracker.
        self.command(pip + ['-c', str(constraints), f'gvhmr=={GVHMR_VERSION}',
                           'ultralytics==8.3.218', 'lapx==0.5.12', 'yacs==0.1.8',
                           'onnxruntime-gpu==1.22.0', 'imageio-ffmpeg==0.6.0', 'pycolmap==3.12.6'],
                     'dependencies', '安装动作恢复依赖')
        # rtmlib's metadata requests CPU ONNX Runtime. Install its code without that
        # conflicting provider; the CUDA distribution above supplies the same API.
        self.command(pip + ['--no-deps', 'rtmlib==0.0.16'], 'dependencies', '安装 GPU 姿态前处理')
        source = self.root / 'sources/Motion2MixamoRig'
        if not (source / 'pyproject.toml').exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            git = shutil.which('git')
            if not git:
                raise RuntimeError('安装算法源码需要 Git，请安装 Git for Windows 后重试。')
            self.command([git, 'clone', 'https://github.com/MaxLiu22/Motion2MixamoRig.git', str(source)],
                         'algorithm', '获取动作算法')
        self.command(['git', '-C', str(source), 'checkout', '--detach', UPSTREAM_COMMIT],
                     'algorithm', '固定算法版本')
        self.command(pip + ['--no-deps', str(source)], 'algorithm', '安装动作算法')
        self.probe()
        with (self.root / 'requirements-lock.txt').open('w', encoding='utf-8') as out:
            subprocess.run([str(py), '-m', 'pip', 'freeze'], stdout=out, check=True,
                           cwd=self.root,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def probe_hands(self):
        """Validate the optional CPU process independently, without downloads."""
        from hand_runtime import python_path, MEDIAPIPE_VERSION, root as hands_root
        py = python_path()
        target = hands_root() / 'hands-status.json'
        atomic_json(target, {'ready': False, 'message': '正在检查本机手指环境'})
        output = self.directory / 'hands-probe.json'
        output.unlink(missing_ok=True)
        try:
            if not py.is_file():
                raise RuntimeError('未找到手指 Python，请选择完整的 AI 离线包目录。')
            try:
                self.command([str(py), '-I', '-B', '-c', HANDS_PROBE_CODE, '-'],
                             'check_hands', '检查本机手指组件', network_required=False, probe_output=output)
            except RuntimeError as exc:
                report = read_json(output, {}) or {}
                detail = report.get('error')
                raise RuntimeError(f'手指环境检查失败：{detail}' if detail else str(exc)) from exc
            report = read_json(output, {}) or {}
            if report.get('ready') is not True or report.get('mediapipe') != MEDIAPIPE_VERSION:
                raise RuntimeError('手指环境检查未返回有效结果，请查看 setup.log。')
            report.update(validation=validation_context(py), checked_at=time.time())
            atomic_json(target, report)
            return report
        except Exception as exc:
            atomic_json(target, {'ready': False, 'message': str(exc), 'checked_at': time.time()})
            raise

    def weights(self):
        # RTMPose replaces ViTPose: skip the unused 2.5 GB ViTPose weights.
        root = self.root / 'models/checkpoints'
        files = []
        for relative, size, checksum in PUBLIC_WEIGHTS:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and target.stat().st_size == size and file_hash(target) == checksum:
                files.append(target)
                continue
            part = target.with_suffix(target.suffix + '.part')
            require_network(self.job.get('network_allowed'))
            url = 'https://huggingface.co/camenduru/GVHMR/resolve/main/' + relative
            for attempt in range(4):
                try:
                    offset = part.stat().st_size if part.exists() else 0
                    if offset == size:
                        break
                    headers = {'Range': f'bytes={offset}-'} if offset else {}
                    request = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(request, timeout=30) as response:
                        append = offset and response.status == 206
                        if not append:
                            offset = 0
                        with part.open('ab' if append else 'wb') as output:
                            while True:
                                self.progress('models', f'下载 {target.name} · {offset / size:.0%}', offset / size)
                                chunk = response.read(4 * 1024 * 1024)
                                if not chunk:
                                    break
                                output.write(chunk)
                                offset += len(chunk)
                    if offset == size:
                        break
                    raise OSError('模型下载尚未完整')
                except InterruptedError:
                    raise
                except (OSError, ValueError):
                    if attempt == 3:
                        raise
                    time.sleep(1)
            if part.stat().st_size != size or file_hash(part) != checksum:
                raise RuntimeError(f'{target.name} 校验失败，未标记为已下载。请移除该 .part 文件后重试。')
            os.replace(part, target)
            files.append(target)
        files.append(self.pose_weight())
        atomic_json(self.root / 'models/weights-manifest.json', {
            'ready': True, 'gvhmr_version': GVHMR_VERSION,
            'source': 'https://huggingface.co/camenduru/GVHMR', 'pose_source': RTMPOSE_URL,
            'files': [{'path': str(p), 'size': p.stat().st_size, 'sha256': file_hash(p)} for p in files]})

    def pose_weight(self):
        relative, size, checksum = PUBLIC_MODELS[3]
        target = self.root / 'models/checkpoints' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and file_hash(target) == checksum:
            return target
        # Reuse a verified first-run cache when upgrading this environment.
        cached = self.root / 'models/torch/hub/checkpoints' / (Path(RTMPOSE_URL).stem + '.onnx')
        part = target.with_suffix('.onnx.part')
        if cached.is_file() and file_hash(cached) == checksum:
            shutil.copy2(cached, part)
        else:
            require_network(self.job.get('network_allowed'))
            archive = self.root / 'tmp/rtmpose.zip.part'
            with urllib.request.urlopen(RTMPOSE_URL, timeout=30) as response, archive.open('wb') as out:
                while True:
                    self.progress('models', '下载姿态模型')
                    chunk = response.read(2 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            with zipfile.ZipFile(archive) as z:
                entries = [item for item in z.infolist() if item.filename.endswith('.onnx')]
                if len(entries) != 1 or entries[0].file_size != size:
                    raise RuntimeError('姿态模型压缩包内容不匹配。')
                with z.open(entries[0]) as src, part.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
        if part.stat().st_size != size or file_hash(part) != checksum:
            raise RuntimeError('姿态模型校验失败，没有启用。')
        os.replace(part, target)
        return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    installer = Installer(args.job)
    started = time.monotonic()
    try:
        with exclusive_runtime('setup'):
            action = installer.job.get('action', 'install')
            if action == 'check':
                installer.probe()
                if installer.job.get('check_hands',True):installer.probe_hands()
            else:
                if action != 'download_models':
                    installer.install()
                if installer.job.get('download_models', True) or action == 'download_models':
                    installer.weights()
                from setup_hands import prepare as prepare_hands
                prepare_hands(installer)
        current = status()
        message = ('环境和模型已就绪' if current.get('ready') else
                   '环境检查完成；还缺少：' + '、'.join(current.get('missing', [])))
        atomic_json(installer.directory / 'result.json', {
            'state': 'completed', 'stage': 'done', 'message': message,
            'runtime': current, 'elapsed_seconds': time.monotonic() - started})
        installer.progress('done', message, 1, 'completed')
        return 0
    except Exception as exc:
        state = 'cancelled' if isinstance(exc, InterruptedError) else 'failed'
        result = {'state': state, 'stage': 'setup', 'message': str(exc)}
        atomic_json(installer.directory / 'result.json', result)
        atomic_json(installer.directory / 'progress.json', result)
        with (installer.directory / 'setup.log').open('a', encoding='utf-8') as log:
            traceback.print_exc(file=log)
        return 2 if state == 'cancelled' else 1


if __name__ == '__main__':
    raise SystemExit(main())

