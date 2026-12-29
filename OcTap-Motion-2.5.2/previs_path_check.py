"""Check the external interpreter's view of a stamped job before starting inference."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile


# Run the check from -c, since opening an installed .py is precisely what may fail.
_PROBE = r"""
import hashlib, json, os, sys, tempfile
from pathlib import Path

request = json.load(sys.stdin)
stage = 'job'
attempted = ''
def choose(paths, check):
    global attempted
    last = None
    for name in paths:
        attempted = name
        try:
            path = Path(name)
            if not path.is_absolute():
                # Downstream workers and saved projects also need a usable absolute path.
                path = path.resolve(strict=True)
            return path, check(path)
        except (OSError, ValueError) as exc:
            last = exc
    raise last

def read_job(path):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != request['job_digest']:
        raise ValueError('job.json content differs')
    marker = path.with_name(request['marker'])
    with marker.open('r+b') as stream:
        if stream.read() != request['nonce'].encode('ascii'):
            raise ValueError('job directory differs')
        with tempfile.TemporaryFile(dir=path.parent) as created:
            created.write(b'OcTap')
            created.flush()
        stream.seek(0)
        stream.write(b'OK')
        stream.flush()
    return json.loads(contents)

def read_worker(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != request['worker_digest']:
        raise ValueError('worker contents differ')
    if os.path.normcase(str(path)) != os.path.normcase(request['workers'][0]):
        # A different spelling must lead to the same installed set of modules.
        for name, digest in job['worker_hashes'].items():
            if Path(name).name != name or hashlib.sha256((path.parent/name).read_bytes()).hexdigest() != digest:
                raise ValueError('installed module differs: ' + name)

try:
    job_path, job = choose(request['jobs'], read_job)
    stage = 'worker'
    worker, _ = choose(request['workers'], read_worker)
    report = dict(ok=True, worker=str(worker), job=str(job_path))
except (OSError, ValueError, KeyError) as exc:
    report = dict(ok=False, stage=stage, path=attempted, error=str(exc))
print('OCTAP_PATH_CHECK ' + json.dumps(report, ensure_ascii=True))
"""


def _spellings(path, directory):
    candidates = [str(path)]
    try:
        candidates.append(str(path.resolve(strict=True)))
        if os.name == 'nt':
            import ctypes
            short_path = ctypes.windll.kernel32.GetShortPathNameW
            size = short_path(str(path), None, 0)
            if size:
                buffer = ctypes.create_unicode_buffer(size)
                if 0 < short_path(str(path), buffer, size) < size:
                    candidates.append(buffer.value)
        candidates.append(os.path.relpath(path, directory))
    except (OSError, ValueError, RuntimeError):
        pass  # A relative path cannot be formed across drive letters.
    return list(dict.fromkeys(candidates))


def verify_paths(python, worker, job_path, *, env=None):
    """Return paths checked by this interpreter; require the parent to see its write."""
    worker = Path(worker).absolute()
    job_path = Path(job_path).absolute()
    directory = job_path.parent
    nonce = secrets.token_hex(16)
    try:
        worker_digest = hashlib.sha256(worker.read_bytes()).hexdigest()
    except OSError as exc:
        raise ValueError(f'插件无法读取预演脚本 {worker}。请点击「检测并修复」。') from exc
    try:
        job_digest = hashlib.sha256(job_path.read_bytes()).hexdigest()
        marker_file = tempfile.NamedTemporaryFile(dir=directory, prefix='.previs-access-', delete=False)
    except OSError as exc:
        raise ValueError(f'插件无法读写任务目录 {directory}。请检查当前用户对该目录的读写权限。') from exc
    marker = Path(marker_file.name)
    try:
        with marker_file:
            marker_file.write(nonce.encode('ascii'))
        request = dict(workers=_spellings(worker, directory), jobs=_spellings(job_path, directory),
                       job_digest=job_digest, worker_digest=worker_digest, marker=marker.name, nonce=nonce)
        try:
            completed = subprocess.run([str(python), '-X', 'utf8', '-I', '-B', '-c', _PROBE],
                cwd=directory, env=env, input=json.dumps(request).encode('ascii'),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f'视频 AI 的 Python 路径检查超时。请重试并导出诊断日志。解释器 {python}') from exc
        except OSError as exc:
            raise ValueError(f'视频 AI 的 Python 无法在任务目录 {directory} 启动。请检查 {python} 与目录访问权限。{exc}') from exc
        prefix = b'OCTAP_PATH_CHECK '
        line = next((s[len(prefix):] for s in reversed(completed.stdout.splitlines()) if s.startswith(prefix)), b'')
        if completed.returncode or not line:
            detail = completed.stderr.decode('utf8', 'replace').strip()[-300:]
            raise ValueError(f'视频 AI 的 Python 未返回路径检查结果（退出码 {completed.returncode}）。请导出诊断日志。{detail}')
        report = json.loads(line)
        if not report['ok']:
            if report['stage'] == 'worker':
                raise ValueError(f'视频 AI 无法读取已安装的预演脚本 {worker}。请允许 {python} 读取插件目录，再点「检测并修复」。{report["error"]}')
            raise ValueError(f'视频 AI 无法读写当前任务目录 {directory}。请允许 {python} 在此目录创建和写入文件，再点「检测并修复」。{report["error"]}')
        if marker.read_bytes() != b'OK' + nonce[2:].encode('ascii'):
            raise ValueError(f'视频 AI 与 Blender 读写的任务目录不同。请确认两者都能访问 {directory} 并导出诊断日志。')
        return Path(report['worker']), Path(report['job'])
    finally:
        marker.unlink(missing_ok=True)
