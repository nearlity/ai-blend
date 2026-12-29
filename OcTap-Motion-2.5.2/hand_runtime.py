"""Lightweight discovery for the optional, isolated CPU finger runtime."""
from pathlib import Path
import os

try:
    from .runtime import runtime_root, validation_context
    from .storage import read_json, data_root
except ImportError:
    from runtime import runtime_root, validation_context
    from storage import read_json, data_root

MEDIAPIPE_VERSION = '0.10.21'
HAND_ALGORITHM = 'octap-hands-palm-swing-v1'
HAND_MODEL_RELATIVE = 'mediapipe/hand_landmarker.task'
HAND_MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
                  'hand_landmarker/float16/1/hand_landmarker.task')
HAND_MODEL_SIZE = 7819105
HAND_MODEL_SHA256 = 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'


def root():
    config = read_json(data_root() / 'runtime-config.json', {}) or {}
    return Path(config.get('hands_root') or runtime_root()).expanduser().resolve()


def python_path(directory=None):
    return Path(directory or root()) / 'hands-runtime' / (
        'Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def model_path(directory=None):
    return Path(directory or root()) / 'models/checkpoints' / HAND_MODEL_RELATIVE


def status(directory=None):
    directory = Path(directory or root())
    py, model = python_path(directory), model_path(directory)
    probe = read_json(directory / 'hands-status.json', {}) or {}
    model_ready = model.is_file() and model.stat().st_size == HAND_MODEL_SIZE
    runtime_ready = (py.is_file() and probe.get('mediapipe') == MEDIAPIPE_VERSION
                     and probe.get('ready') is True
                     and probe.get('validation') == validation_context(py))
    return {'ready': bool(runtime_ready and model_ready), 'runtime_ready': bool(runtime_ready),
            'model_ready': model_ready, 'python': str(py), 'model': str(model),
            'device': 'CPU', 'probe': probe}
