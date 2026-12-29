"""Prepare fingers independently; never install packages into the CUDA runtime."""
from pathlib import Path
import os
import shutil
import sys
import urllib.request

try:
    from .hand_runtime import (MEDIAPIPE_VERSION, HAND_MODEL_URL, HAND_MODEL_SIZE,
        HAND_MODEL_SHA256, python_path, model_path, status)
    from .runtime import require_network
    from .storage import file_hash, atomic_json
except ImportError:
    from hand_runtime import (MEDIAPIPE_VERSION, HAND_MODEL_URL, HAND_MODEL_SIZE,
        HAND_MODEL_SHA256, python_path, model_path, status)
    from runtime import require_network
    from storage import file_hash, atomic_json


def prepare(installer):
    """Use setup_runtime.Installer's cancellation, progress and network policy."""
    try:
        from .hand_runtime import root as hands_root
    except ImportError:
        from hand_runtime import root as hands_root
    root = hands_root()
    py, target = python_path(root), model_path(root)
    ready = False
    if py.is_file():
        try:
            installer.probe_hands()
        except InterruptedError:
            raise
        except RuntimeError as exc:
            try:
                from .setup_runtime import externally_managed
            except ImportError:
                from setup_runtime import externally_managed
            if externally_managed(py):
                raise RuntimeError(f'{exc} 离线包未被修改，请重新选择完整的 AI 离线包。') from exc
        else:
            ready = True
    if not ready:
        require_network(installer.job.get('network_allowed'))
        uv = shutil.which('uv')
        command = [uv] if uv else [sys.executable, '-m', 'uv']
        if not py.exists():
            installer.command(command + ['venv', '--python', '3.11', str(root / 'hands-runtime')],
                              'hands', '准备手指环境')
        installer.command(command + ['pip', 'install', '--python', str(py),
            f'mediapipe=={MEDIAPIPE_VERSION}', 'numpy==1.26.4', 'opencv-contrib-python==4.11.0.86'],
            'hands', '安装手指组件')
        installer.probe_hands()
    if not (target.is_file() and target.stat().st_size == HAND_MODEL_SIZE
            and file_hash(target) == HAND_MODEL_SHA256):
        require_network(installer.job.get('network_allowed'))
        installer.progress('hands', '下载手指模型')
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix('.part')
        with urllib.request.urlopen(HAND_MODEL_URL, timeout=60) as response, part.open('wb') as stream:
            while block := response.read(1024 * 1024):
                if installer.cancelled():
                    raise InterruptedError('已取消手指准备。')
                stream.write(block)
        if part.stat().st_size != HAND_MODEL_SIZE or file_hash(part) != HAND_MODEL_SHA256:
            raise ValueError('手指模型校验失败，请重试。')
        os.replace(part, target)
    atomic_json(target.with_suffix('.json'), {'version': 'float16/1', 'url': HAND_MODEL_URL,
        'size': HAND_MODEL_SIZE, 'sha256': HAND_MODEL_SHA256, 'mediapipe': MEDIAPIPE_VERSION})
    installer.progress('hands', '手指已就绪')
    return status(root)
