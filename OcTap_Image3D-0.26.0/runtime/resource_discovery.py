"""Bounded metadata discovery. Never execute, copy or migrate a candidate."""
from collections import deque
import os
from pathlib import Path
try:
    from . import runtime_locations as locations, paint_runtime
    from .mesh_asset import no_links
except ImportError:
    import runtime_locations as locations, paint_runtime
    from mesh_asset import no_links

SKIP = {'venv', '.venv', 'models', 'cache', 'jobs', 'logs', 'backups', 'source',
        'sources', 'site-packages', 'node_modules', '__pycache__', 'hf-cache', 'pip-cache'}


def discover(directory, current, validate, *, max_depth=4, max_directories=256):
    root = no_links(Path(directory).absolute())
    if not root.is_dir() or root == root.parent:
        raise ValueError('请选择具体资源文件夹，不要选择整个磁盘')
    try:
        from . import resource_library
    except ImportError:
        import resource_library
    found = {key: [] for key in resource_library.FIELDS}
    queue = deque([(root, 0)]); visited = 0; truncated = False; packages = False
    while queue and visited < max_directories:
        folder, depth = queue.popleft(); visited += 1
        try:
            if (folder/'resource-manifest.json').is_file():
                resource_library.verify('generate',folder)
                found['generate'].append(str(folder));continue
            feature = locations.identify(folder)
            if feature:
                if validate(feature, str(folder)): found[feature].append(str(folder))
                continue
            if (folder / 'models/hunyuan3d-delight-v2-0/model_index.json').is_file():
                paint_runtime.verify(folder)
                found['paint'].append(str(folder)); continue
            markers=dict(paint21='models/hunyuan3d-2.1/hunyuan3d-paintpbr-v2-1/model_index.json',
                pixal='models/pixal3d/pipeline.json',hi3d='models/hi3d/model_index.json',
                encoder='models/trellis2-4b/ckpts/shape_enc_next_dc_f16c32_fp16.safetensors',
                trellis2='trellis2_runtime.json',flux='flux_runtime.json')
            detected=False
            for key,marker in markers.items():
                if (folder/marker).is_file():
                    resource_library.verify(key,folder)
                    found[key].append(str(folder));detected=True
            if detected:continue
            children = []
            with os.scandir(folder) as entries:
                for entry_index,entry in enumerate(entries):
                    if entry_index>=512:truncated=True;break
                    if entry.is_file(follow_symlinks=False) and entry.name.lower().endswith('.zip'): packages = True
                    if depth >= max_depth or entry.name.lower() in SKIP or entry.name.startswith('.'): continue
                    if entry.is_dir(follow_symlinks=False):
                        try: path = no_links(Path(entry.path))
                        except ValueError: continue
                        if visited + len(queue) + len(children) >= max_directories:
                            truncated = True; break
                        children.append(path)
            queue.extend((child, depth + 1) for child in sorted(children))
        except (OSError, ValueError): continue
    selected, ambiguous = {}, {}
    for feature, candidates in found.items():
        previous = current.get(feature)
        # Keep a valid explicitly registered path, even outside the selected folder.
        if previous:
            try:
                if feature in locations.OWNERS:valid=validate(feature,previous)
                else:resource_library.verify(feature,previous);valid=True
                if valid: selected[feature] = str(Path(previous).absolute()); continue
            except (OSError, ValueError): pass
        if len(candidates) == 1: selected[feature] = candidates[0]
        elif candidates: ambiguous[feature] = candidates
    return dict(selected=selected, ambiguous=ambiguous, found=found, visited=visited,
                truncated=truncated or bool(queue), packages=packages, root=str(root))
