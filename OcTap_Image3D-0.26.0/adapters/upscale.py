"""Validate local neural upscaling assets without AI dependencies."""
import json
from pathlib import Path

from .background import _png
from .depth import _object_without_duplicates, _reject_constant


def read_upscale_asset(manifest):
    path = Path(manifest).resolve()
    if not path.is_file() or not 0 < path.stat().st_size <= 1024 * 1024:
        raise ValueError('高清结果清单缺失或大小超限')
    info = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_object_without_duplicates,
                      parse_constant=_reject_constant)
    if (not isinstance(info, dict) or type(info.get('schema_version')) is not int
            or info['schema_version'] != 1 or info.get('kind') != 'upscale'
            or info.get('origin') != 'top-left' or not isinstance(info.get('metadata'), dict)):
        raise ValueError('高清结果清单格式不兼容')
    width, height = info.get('width'), info.get('height')
    if type(width) is not int or type(height) is not int or min(width, height) < 1 or width * height > 16777216:
        raise ValueError('高清结果尺寸超限')
    meta = info['metadata']
    scale = meta.get('scale')
    source = meta.get('source_size')
    if (type(scale) is not int or scale not in (2, 4) or not isinstance(source, list) or len(source) != 2
            or any(type(n) is not int or n < 1 for n in source)
            or (width, height) != tuple(n * scale for n in source)):
        raise ValueError('高清结果倍率或源尺寸不匹配')
    try:
        rgba = _png(path.parent, info.get('rgba_file'), 'rgba.png', info.get('rgba_sha256'), (width, height))
    except ValueError as exc:
        raise ValueError(str(exc).replace('去背景', '高清')) from exc
    with rgba.open('rb') as stream:
        header = stream.read(26)
    if header[24:26] != bytes((8, 6)):
        raise ValueError('高清结果必须为 8 位 RGBA PNG')
    return info
