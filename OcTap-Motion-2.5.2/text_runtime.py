"""Small, explicitly refreshed text-runtime snapshots; no model reads in draw."""
import json
import hashlib
import os
from pathlib import Path
import sys

try:
    from .storage import data_root, read_json
    from .runtime import runtime_root
except ImportError:
    from storage import data_root, read_json
    from runtime import runtime_root

_status = {'ready': False, 'message': '尚未检查', 'root': '', 'backend': ''}


def root(configured=None):
    if configured is None:
        configured = (read_json(data_root() / 'settings.json', {}) or {}).get('text_root', '')
    return Path(configured).expanduser().resolve() if configured else runtime_root() / 'text'


def snapshot():
    return dict(_status)


def inspect(directory):
    directory = Path(directory).resolve()
    config_path = directory / 'runtime.json'
    if not config_path.is_file() or config_path.stat().st_size > 1024 * 1024:
        raise ValueError('请选择完整的文字环境目录')
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    if not isinstance(config, dict):
        raise ValueError('文字环境配置格式无效')
    if config.get('backend', 'vulkan') not in ('vulkan', 'cpu'):
        raise ValueError('文字后端配置无效')
    paths = {}
    for key in ('executable', 'motion_model', 'text_encoder'):
        value = config.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError('文字环境缺少配置：' + key)
        paths[key] = (directory / value).resolve()
    paths['tokenizer'] = paths['text_encoder'].parent / 'tokenizer.gguf'
    dlls = ('ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-vulkan.dll',
            'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcomp140.dll')
    for name in dlls:
        paths[name] = paths['executable'].parent / name
    missing = [name for name, path in paths.items() if not path.is_file() or path.stat().st_size <= 0]
    if missing:
        raise FileNotFoundError('文字环境缺少文件：' + ', '.join(missing))
    return config, paths


def refresh(configured=None):
    global _status
    directory = root(configured)
    try:
        config, _paths = inspect(directory)
        _status = {'ready': True, 'message': '文件齐全', 'root': str(directory),
                   'backend': config.get('backend', 'vulkan')}
    except (OSError, ValueError, TypeError) as exc:
        _status = {'ready': False, 'message': str(exc), 'root': str(directory), 'backend': ''}
    return snapshot()


def authoring_executable(directory, config=None):
    directory = Path(directory).resolve()
    if config is None:
        config, _paths = inspect(directory)
    bundled = Path(__file__).with_name('kimodo_author.json')
    if bundled.is_file():
        metadata = json.loads(bundled.read_text('utf-8'))
        path = bundled.with_name('kimodo_author.exe')
        if metadata.get('contract') != 'octap-kimodo-author-v1':
            raise ValueError('文字创作程序版本不匹配，请重新安装插件')
        if any(config.get(key) != metadata.get(key) for key in ('source_commit','ggml_commit')):
            raise ValueError('当前文字环境与创作程序不兼容，请使用配套 Kimodo 环境')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != metadata.get('sha256'):
            raise ValueError('文字创作程序缺失或校验失败，请重新安装插件')
        return path
    if config.get('authoring_contract') != 'octap-kimodo-author-v1':
        raise ValueError('请更新文字环境以使用分段、条件或续接功能')
    name = config.get('authoring_executable', '')
    if not isinstance(name, str) or not name:
        raise ValueError('文字创作程序未配置')
    path = (directory/name).resolve()
    if not path.is_relative_to(directory) or not path.is_file() or path.stat().st_size > 16*1024*1024:
        raise ValueError('文字创作程序缺失，请更新文字环境')
    if hashlib.sha256(path.read_bytes()).hexdigest() != config.get('authoring_sha256'):
        raise ValueError('文字创作程序校验失败，请重新安装文字环境更新')
    return path


def python_executable():
    candidate = Path(sys.prefix) / 'bin' / ('python.exe' if os.name == 'nt' else 'python3')
    if not candidate.is_file():
        raise ValueError('未找到 Blender 随附的 Python')
    return candidate
