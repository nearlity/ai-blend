"""Fill empty optional-engine directories from sibling folders of known AI roots.

Only empty preferences are set, only when exactly one candidate matches, and
only file existence is checked here (catalog sizes/SHA are verified before use).
"""
from pathlib import Path

MARKERS = {
    'trellis2_runtime_root': ('trellis2_runtime.json',),
    'flux_runtime_root': ('flux_runtime.json',),
    'paint21_runtime_root': ('models/hunyuan3d-2.1/hunyuan3d-paintpbr-v2-1/model_index.json', 'source/hy3dpaint'),
    'pixal_runtime_root': ('models/pixal3d/pipeline.json', 'venv/Scripts/python.exe'),
    'pixal_encoder_root': ('models/trellis2-4b/ckpts/shape_enc_next_dc_f16c32_fp16.safetensors',),
    'hi3d_runtime_root': ('models/hi3d/model_index.json', 'venv/Scripts/python.exe'),
}
ROOT_FIELDS = ('runtime_root', 'hunyuan_runtime_root', 'paint_runtime_root', 'gen_runtime_root', 'pro_runtime_root',
               'ai_install_location', 'paint21_runtime_root', 'pixal_runtime_root', 'hi3d_runtime_root',
               'trellis2_runtime_root', 'flux_runtime_root')


def candidates(parents, limit=256):
    found = {field: [] for field in MARKERS}
    seen = 0
    for parent in parents:
        try:
            children = sorted(p for p in Path(parent).iterdir() if p.is_dir())
        except OSError:
            continue
        for child in children:
            seen += 1
            if seen > limit:
                return found
            for field, markers in MARKERS.items():
                if all((child/marker).exists() for marker in markers) and child not in found[field]:
                    found[field].append(child)
    return found


def fill(prefs, abspath=lambda value: value):
    """Return {field: path} that was filled into empty preferences."""
    parents = []
    for field in ROOT_FIELDS:
        value = (getattr(prefs, field, '') or '').strip()
        if not value:
            continue
        path = Path(abspath(value))
        for parent in (path.parent, path) if field == 'ai_install_location' else (path.parent,):
            if parent.is_dir() and parent not in parents:
                parents.append(parent)
    filled = {}
    for field, paths in candidates(parents).items():
        if (getattr(prefs, field, '') or '').strip() or len(paths) != 1:
            continue
        setattr(prefs, field, str(paths[0]))
        filled[field] = str(paths[0])
    return filled
