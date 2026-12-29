"""Bounded, read-only discovery of an extracted resource folder."""
from collections import deque
from pathlib import Path
import ast
import json
import os
import zipfile

LABELS = {'runtime': '视频 AI', 'hands': '手指识别', 'smplx': '人体模型', 'library': '动作 / 角色库', 'text': '文字 AI'}
SKIP = {'cache', 'download-cache', 'tmp', 'temp', 'install-temp', 'jobs', 'logs', 'backups',
        'node_modules', '__pycache__', '.git', '.venv', 'source', 'sources',
        'runtime', 'hands-runtime', 'native', 'site-packages', 'lib', 'scripts'}


def valid_smplx(path):
    """Read the template header only; never load untrusted pickle or model arrays."""
    try:
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if Path(n).name == 'v_template.npy')
            with archive.open(name) as stream:
                prefix = stream.read(12)
                if prefix[:6] != b'\x93NUMPY' or prefix[6] not in (1, 2, 3):
                    return False
                size = 2 if prefix[6] == 1 else 4
                length = int.from_bytes(prefix[8:8 + size], 'little')
                if not 0 < length < 4096:
                    return False
                header = prefix[8 + size:] + stream.read(length - (4 - size))
                return tuple(ast.literal_eval(header.decode('latin1')).get('shape', ())) == (10475, 3)
    except (OSError, ValueError, SyntaxError, KeyError, StopIteration, zipfile.BadZipFile):
        return False


def discover(directory, current=None, *, max_depth=4, max_directories=256):
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('请选择已解压的资源文件夹')
    if root == Path(root.anchor):
        raise ValueError('请选择资源文件夹，不要选择整个磁盘')
    found = {key: [] for key in LABELS}
    queue = deque([(root, 0)])
    visited = 0
    truncated = False
    while queue and visited < max_directories:
        folder, depth = queue.popleft()
        visited += 1
        terminal = False
        try:
            if ((folder / 'hands-runtime/Scripts/python.exe').is_file()
                    and (folder / 'models/checkpoints/mediapipe/hand_landmarker.task').is_file()):
                found['hands'].append(str(folder)); terminal = True
            if (folder / 'runtime/Scripts/python.exe').is_file() and (folder / 'models').is_dir():
                found['runtime'].append(str(folder)); terminal = True
                for candidate in (folder / 'models/smplx/SMPLX_NEUTRAL.npz', folder / 'models/SMPLX_NEUTRAL.npz'):
                    if candidate.is_file() and valid_smplx(candidate):
                        found['smplx'].append(str(candidate))
                # A text runtime may be bundled alongside the video models.
                if (folder / 'text').is_dir():
                    queue.append((folder / 'text', depth + 1))
            if (folder / '.octap/index.json').is_file():
                index = json.loads((folder / '.octap/index.json').read_text('utf-8-sig'))
                if isinstance(index, dict) and isinstance(index.get('assets'), dict):
                    found['library'].append(str(folder)); terminal = True
            if (folder / 'runtime.json').is_file():
                try:
                    from .text_runtime import inspect
                except ImportError:
                    from text_runtime import inspect
                try:
                    inspect(folder)
                    found['text'].append(str(folder)); terminal = True
                except (OSError, ValueError, TypeError):
                    pass
            model = folder / 'SMPLX_NEUTRAL.npz'
            if model.is_file() and valid_smplx(model):
                found['smplx'].append(str(model))
            if terminal or depth >= max_depth:
                continue
            with os.scandir(folder) as entries:
                children = []
                for item in entries:
                    if item.name.lower() in SKIP or item.name.startswith('.'):
                        continue
                    if item.is_dir(follow_symlinks=False):
                        path = Path(item.path)
                        # Do not follow junctions into another resource tree.
                        if path.resolve() != path.absolute():
                            continue
                        children.append(path)
                        if len(children) + len(queue) + visited >= max_directories:
                            truncated = True
                            break
                queue.extend((p, depth + 1) for p in sorted(children))
        except (OSError, ValueError, TypeError):
            continue
    selected, ambiguous = {}, {}
    for key, candidates in found.items():
        candidates = sorted(set(candidates))
        previous = (current or {}).get(key)
        matching = next((p for p in candidates if previous and Path(p).resolve() == Path(previous).resolve()), None)
        if matching or len(candidates) == 1:
            selected[key] = matching or candidates[0]
        elif candidates:
            ambiguous[key] = candidates
    return {'root': str(root), 'selected': selected, 'ambiguous': ambiguous,
            'visited': visited, 'truncated': truncated or bool(queue)}


def current_paths():
    try:
        from . import runtime, text_runtime, hand_runtime
        from .storage import data_root, read_json
    except ImportError:
        import runtime, text_runtime, hand_runtime
        from storage import data_root, read_json
    settings = read_json(data_root() / 'settings.json', {}) or {}
    return {'runtime': str(runtime.runtime_root()), 'hands': str(hand_runtime.root()), 'text': str(text_runtime.root()),
            'library': settings.get('library_path', ''),
            'smplx': runtime.discover_models()['smplx']['path']}
