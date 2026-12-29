"""Read bounded, hash-checked generated meshes; no pickle or external references."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

try:
    from ..runtime.mesh_asset import json_file, no_links, read_asset, read_npz
except ImportError:
    from mesh_asset import json_file, no_links, read_asset, read_npz


def read_generated_asset(manifest):
    path = no_links(manifest)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 1024 * 1024:
        raise ValueError('生成资产 manifest 无效')
    info = json_file(path)
    if 'schema' in info:
        result = read_asset(path)
        metadata = result['provenance']
        size = metadata.get('input_size', [0, 0])
        return dict(result, metadata=metadata, width=size[0], height=size[1])
    if type(info.get('schema_version')) is not int or info['schema_version'] != 1 or info.get('kind') != 'generate':
        raise ValueError('生成资产版本无效')
    width, height = info.get('width'), info.get('height')
    if (type(width) is not int or type(height) is not int or min(width, height) < 1
            or width * height > 33554432):
        raise ValueError('生成资产图像尺寸无效')
    metadata = info.get('metadata')
    if not isinstance(metadata, dict):
        raise ValueError('生成资产缺少来源信息')
    entry = info.get('mesh', {})
    mesh_path = no_links(path.parent / 'mesh.npz')
    if (entry.get('file') != 'mesh.npz' or mesh_path.is_symlink()
            or not mesh_path.is_file() or type(entry.get('size')) is not int
            or not 0 < entry['size'] <= 32 * 1024 * 1024
            or mesh_path.stat().st_size != entry['size']):
        raise ValueError('生成网格路径或大小无效')
    data = mesh_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry.get('sha256'):
        raise ValueError('生成网格校验失败')
    allowed = {'vertices.npy', 'faces.npy', 'colors.npy', 'uv.npy', 'front.npy'}
    with zipfile.ZipFile(mesh_path) as archive:
        entries = archive.infolist()
        if ({item.filename for item in entries} != allowed or len(entries) != len(allowed)
                or sum(item.file_size for item in entries) > 32 * 1024 * 1024):
            raise ValueError('生成网格内容超出预算')
    arrays = read_npz(mesh_path, {'vertices': ('f', (100002, 3)), 'faces': ('iu', (100000, 3)),
        'colors': ('f', (100002, 4)), 'uv': ('f', (100002, 2)), 'front': ('u', (100000,))},
        decoded_limit=32 * 1024 * 1024)
    vertices, faces, colors, uv = (arrays[key] for key in ('vertices', 'faces', 'colors', 'uv'))
    front = arrays['front']
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not 4 <= len(vertices) <= 100002
            or vertices.dtype.kind != 'f' or not np.isfinite(vertices).all()
            or np.abs(vertices).max() > 100):
        raise ValueError('生成顶点无效')
    if (faces.ndim != 2 or faces.shape[1] != 3 or not 4 <= len(faces) <= 100000
            or faces.dtype.kind not in 'iu' or faces.min() < 0 or faces.max() >= len(vertices)
            or np.any(faces[:, 0] == faces[:, 1]) or np.any(faces[:, 1] == faces[:, 2])
            or np.any(faces[:, 0] == faces[:, 2])):
        raise ValueError('生成面索引无效')
    if (colors.shape not in {(len(vertices), 3), (len(vertices), 4)} or colors.dtype.kind != 'f'
            or not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 1))
            or uv.shape != (len(vertices), 2) or uv.dtype.kind != 'f'
            or not np.isfinite(uv).all() or np.abs(uv).max() > 100):
        raise ValueError('生成颜色或 UV 无效')
    if front.shape != (len(faces),) or front.dtype != np.uint8 or np.any(front > 1):
        raise ValueError('生成面标记无效')
    return {**info, 'vertices':vertices, 'faces':faces, 'colors':colors, 'uv':uv, 'front':front}
