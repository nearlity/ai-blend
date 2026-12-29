"""Discovery and isolated execution of the optional, local SOMA motion model."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

MODEL = 'mmm_v6_soma_fp32.onnx'
CHECKSUM = '856419dc72aeb14e591eebf4dd0ea05734a2506ddb00bcd39dd6dac2ad60f4fb'
SIZE = 757864273
REVISION = '54fc563aeaaf819a753d72cc9fdc6713989cdd43'
COMPONENT = '0.2.0-' + CHECKSUM[:12]


def model_path(root):
    if __package__:
        from .storage import data_root, read_json
    else:
        from storage import data_root, read_json
    configured = (read_json(data_root() / 'runtime-config.json', {}) or {}).get('motionbricks_root')
    if configured:
        return Path(configured) / MODEL
    root = Path(root)
    # Offline component installations move as a group. An unpacked standalone
    # runtime stores optional checkpoints under its own models directory.
    if root.parent.name == 'video' and root.parent.parent.name == 'components':
        return root.parent.parent / 'motionbricks' / COMPONENT / MODEL
    return root / 'models' / 'checkpoints' / 'motionbricks' / MODEL


def verify_model(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError('请安装 MotionBricks SOMA 离线模型，或检查模型文件是否完整')
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 ** 2), b''):
            digest.update(block)
    if digest.hexdigest() != CHECKSUM:
        raise ValueError('MotionBricks 模型校验失败，请重新导入官方 FP32 权重')
    return path


def install_model(source, *, root=None):
    """Import an official ONNX offline, committing only after verification."""
    destination = model_path(root or _runtime().runtime_root())
    destination.parent.mkdir(parents=True, exist_ok=True)
    assets = Path(__file__).with_name('assets')
    for name in ('motionbricks-NOTICE.txt', 'motionbricks-model-license.pdf'):
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as staging:
            temporary = Path(staging.name)
        try:
            shutil.copyfile(assets / name, temporary)
            os.replace(temporary, destination.parent / name)
        finally:
            temporary.unlink(missing_ok=True)
    if destination.is_file():
        try:
            return verify_model(destination)
        except ValueError:
            if Path(source).resolve() == destination.resolve():
                raise
    if not Path(source).is_file() or Path(source).stat().st_size != SIZE:
        raise ValueError('请选取完整的 MotionBricks SOMA FP32 ONNX')
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as staging:
        temporary = Path(staging.name)
    try:
        shutil.copyfile(source, temporary)
        verify_model(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _runtime():
    try:
        from . import runtime
    except ImportError:
        import runtime
    return runtime


def status():
    runtime = _runtime()
    path = model_path(runtime.runtime_root())
    py = runtime.runtime_python()
    return dict(model=str(path), python=str(py), ready=py.is_file() and path.is_file()
                and path.stat().st_size == SIZE)


def transition_anchors(first, last, fixed, fps):
    """Split long transitions at original poses, within the SOMA model's native duration."""
    import math
    if not math.isfinite(fps) or not 1 <= fps <= 240 or not 0 < last-first < 10000:
        raise ValueError('MotionBricks 帧范围或帧率无效')
    anchors = [first]
    for end in [*sorted(set(fixed)), last]:
        start = anchors[-1]
        distance = end-start
        segments = max(1, math.ceil(distance / max(1, math.floor(57.5*fps/30))))
        for i in range(1, segments+1):
            f = start+round(distance*i/segments)
            if not 16.5 <= (f-anchors[-1])*30/fps <= 57.5:
                raise ValueError('相邻保留姿态需要间隔至少约 0.57 秒')
            anchors.append(f)
    return anchors


def refine_motion(root_positions, local_quaternions, fps, start_index, end_index, *, config=None):
    import numpy as np
    config = status() if config is None else config
    if not config['ready']:
        raise ValueError('请先安装视频 AI 环境和 MotionBricks SOMA 离线模型')
    roots = np.asarray(root_positions, dtype=np.float64)
    local = np.asarray(local_quaternions, dtype=np.float64)
    if (roots.ndim != 2 or not 1 <= len(roots) <= 10000 or roots.shape[1] != 3
            or local.shape != (len(roots), 30, 4)):
        raise ValueError('MotionBricks 需要逐帧 SOMA30 动作')
    args = dict(model=config['model'], fps=float(fps), start=start_index, end=end_index)
    with tempfile.TemporaryDirectory(prefix='octap-motionbricks-') as directory:
        folder = Path(directory)
        (folder / 'request.json').write_text(json.dumps(args, allow_nan=False), encoding='utf8')
        np.savez(folder / 'source.npz', roots=roots, quats=local)
        cmd = [config['python'], '-E', '-s', '-B', '-X', 'utf8',
               str(Path(__file__).with_name('motionbricks_inference.py')), directory]
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        try:
            run = subprocess.run(cmd, cwd=folder, capture_output=True, timeout=120, creationflags=flags)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('MotionBricks 本次推理超过 120 秒') from exc
        if run.returncode:
            detail = run.stderr.decode('utf8', errors='replace').strip().splitlines()
            raise RuntimeError(detail[-1] if detail else 'MotionBricks 离线推理未完成')
        diagnostics = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        diagnostics['model_sha256'] = CHECKSUM
        with np.load(folder / 'result.npz', allow_pickle=False) as result:
            return dict(root_positions=result['roots'], local_quaternions=result['quats'],
                        diagnostics=diagnostics)
