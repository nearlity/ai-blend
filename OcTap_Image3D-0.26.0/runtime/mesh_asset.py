"""Immutable mesh revisions, self-contained appearance and bounded numeric I/O."""
import ast
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
import uuid
import zipfile

import numpy as np

DEFAULT_WORK_FACES = 100000
WORK_FACES, WORK_VERTICES = 2000000, 1000002
SOURCE_FACES, SOURCE_VERTICES = 2000000, 1000002
ARRAY_BYTES = ARCHIVE_BYTES = 256 * 1024 ** 2
DECODED_BYTES = 512 * 1024 ** 2
TEXTURE_BYTES = 128 * 1024 ** 2
TEXTURES_BYTES = 256 * 1024 ** 2
ASSET_BYTES = 768 * 1024 ** 2
STAGE_TEMP_BYTES = 2 * 1024 ** 3
MAX_PIXELS, MAX_MEMBERS, MAX_UV = 32000000, 32, 8
DTYPES = {'<f4', '<f8', '<i4', '<i8', '<u4', '<u8', '|u1'}


def no_links(path):
    path = Path(path).absolute()
    for item in (path, *path.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('资产路径不能包含符号链接或重解析目录')
    return path


def relative_file(root, name):
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name or '\0' in name
            or any(part in {'', '.', '..'} for part in name.split('/'))):
        raise ValueError('资产文件路径无效')
    return no_links(Path(root) / name)


def sha256(path):
    digest = hashlib.sha256()
    count = 0
    with no_links(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            count += len(data)
            if count > ASSET_BYTES:
                raise ValueError('资产文件超出预算')
            digest.update(data)
    return digest.hexdigest()


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def json_file(path, limit=1024 * 1024):
    path = no_links(path)
    if not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError('资产 manifest 大小无效')
    with path.open('rb') as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('资产 manifest 超出预算')
    def invalid(value):
        raise ValueError('非有限 JSON 数值：' + value)
    result = json.loads(raw, parse_constant=invalid)
    if not isinstance(result, dict):
        raise ValueError('资产 manifest 不是对象')
    return result


def _npy_header(stream, size, rule):
    if stream.read(6) != b'\x93NUMPY':
        raise ValueError('NPY magic 无效')
    version = stream.read(2)
    if version == b'\x01\x00':
        length_bytes, fmt, offset = 2, '<H', 10
    elif version in (b'\x02\x00', b'\x03\x00'):
        length_bytes, fmt, offset = 4, '<I', 12
    else:
        raise ValueError('NPY 版本无效')
    raw = stream.read(length_bytes)
    if len(raw) != length_bytes:
        raise ValueError('NPY header 截断')
    length = struct.unpack(fmt, raw)[0]
    if not 0 < length <= 4096 or offset + length > size:
        raise ValueError('NPY header 超出预算')
    try:
        header = ast.literal_eval(stream.read(length).decode('utf-8' if version[0] == 3 else 'latin1').strip())
    except (ValueError, SyntaxError, UnicodeError, RecursionError) as exc:
        raise ValueError('NPY header 无效') from exc
    if (not isinstance(header, dict) or set(header) != {'descr', 'shape', 'fortran_order'}
            or not isinstance(header['descr'], str) or header['descr'] not in DTYPES
            or header['fortran_order'] is not False):
        raise ValueError('NPY dtype 或存储顺序无效')
    kind, bounds = rule
    shape = header['shape']
    dtype = np.dtype(header['descr'])
    if dtype.kind not in kind or not isinstance(shape, tuple) or len(shape) != len(bounds):
        raise ValueError('NPY dtype 或维度无效')
    elements = 1
    for dimension, bound in zip(shape, bounds):
        if type(dimension) is not int or not 0 < dimension <= bound:
            raise ValueError('NPY shape 超出预算')
        if elements > ARRAY_BYTES // dtype.itemsize // dimension:
            raise ValueError('NPY 乘积超出预算')
        elements *= dimension
    payload = elements * dtype.itemsize
    if size != offset + length + payload:
        raise ValueError('NPY payload 长度不匹配')
    return dtype, shape, offset + length, payload


def inspect_npz(path, rules, *, decoded_limit=DECODED_BYTES):
    path = no_links(path)
    if not path.is_file() or not 0 < path.stat().st_size <= ARCHIVE_BYTES:
        raise ValueError('网格压缩文件超出预算')
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if (len(entries) > MAX_MEMBERS or len(entries) != len(rules)
                or {item.filename for item in entries} != {key + '.npy' for key in rules}):
            raise ValueError('网格成员重复、缺失或未知')
        if sum(item.file_size for item in entries) > decoded_limit + MAX_MEMBERS * 4108:
            raise ValueError('网格解码超出预算')
        headers = {}
        total = 0
        for item in entries:
            if (item.flag_bits & 1 or stat.S_ISLNK(item.external_attr >> 16)
                    or item.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}):
                raise ValueError('网格成员类型无效')
            key = item.filename[:-4]
            with archive.open(item) as stream:
                headers[key] = _npy_header(stream, item.file_size, rules[key])
            total += headers[key][3]
            if total > decoded_limit:
                raise ValueError('网格解码超出预算')
    return headers, total


def read_npz(path, rules, *, decoded_limit=DECODED_BYTES):
    headers, _ = inspect_npz(path, rules, decoded_limit=decoded_limit)
    result = {}
    with zipfile.ZipFile(path) as archive:
        for key, (dtype, shape, offset, size) in headers.items():
            with archive.open(key + '.npy') as stream:
                stream.read(offset)
                payload = stream.read(size + 1)
                if len(payload) != size:
                    raise ValueError('NPY payload 改变')
            result[key] = np.frombuffer(payload, dtype=dtype).reshape(shape).copy()
    return result


def _mesh_rules(uv_names, source=False, attributes=()):
    if (not isinstance(uv_names, list) or len(uv_names) > MAX_UV or len(set(uv_names)) != len(uv_names)
            or any(not isinstance(name, str) or not 0 < len(name) <= 63 for name in uv_names)):
        raise ValueError('UV 集名称无效')
    if (not isinstance(attributes, (list, tuple)) or set(attributes) - {'colors', 'normals'}
            or len(set(attributes)) != len(attributes)):
        raise ValueError('网格属性无效')
    vertices, faces = (SOURCE_VERTICES, SOURCE_FACES) if source else (WORK_VERTICES, WORK_FACES)
    rules = {'vertices': ('f', (vertices, 3)), 'faces': ('iu', (faces, 3)),
             'material_indices': ('iu', (faces,))}
    rules.update({f'uv_{i}': ('f', (faces, 3, 2)) for i in range(len(uv_names))})
    if 'colors' in attributes:
        rules['colors'] = ('f', (vertices, 4))
    if 'normals' in attributes:
        rules['normals'] = ('f', (faces, 3, 3))
    return rules


def _flatten(mesh):
    uv = mesh.get('uv_sets', {})
    if not isinstance(uv, dict):
        raise ValueError('UV 集无效')
    names = sorted(uv)
    arrays = {key: mesh[key] for key in ('vertices', 'faces', 'material_indices')}
    arrays.update({f'uv_{i}': uv[name] for i, name in enumerate(names)})
    attrs = [key for key in ('colors', 'normals') if key in mesh]
    arrays.update({key: mesh[key] for key in attrs})
    return arrays, names, attrs


def _validate_arrays(arrays, names, attributes, material_count, source=False):
    rules = _mesh_rules(names, source, attributes)
    if set(arrays) != set(rules):
        raise ValueError('网格数组成员无效')
    total = 0
    for key, array in arrays.items():
        kinds, bounds = rules[key]
        if (not isinstance(array, np.ndarray) or array.dtype.kind not in kinds
                or array.ndim != len(bounds) or any(not 0 < size <= bound for size, bound in zip(array.shape, bounds))
                or array.nbytes > ARRAY_BYTES or not np.isfinite(array).all()):
            raise ValueError('网格数组无效：' + key)
        total += array.nbytes
    if total > DECODED_BYTES:
        raise ValueError('网格数组超出解码预算')
    vertices, faces = arrays['vertices'], arrays['faces']
    nv, nf = len(vertices), len(faces)
    if vertices.shape != (nv, 3) or nv < 3 or np.abs(vertices).max() > 100:
        raise ValueError('网格顶点无效')
    if (faces.shape != (nf, 3) or faces.min() < 0 or faces.max() >= nv
            or np.any(faces[:, 0] == faces[:, 1]) or np.any(faces[:, 1] == faces[:, 2])
            or np.any(faces[:, 2] == faces[:, 0])):
        raise ValueError('网格面索引无效')
    indices = arrays['material_indices']
    if indices.shape != (nf,) or indices.min() < 0 or indices.max() >= material_count:
        raise ValueError('每面材质索引无效')
    for i in range(len(names)):
        uv = arrays[f'uv_{i}']
        if uv.shape != (nf, 3, 2) or np.abs(uv).max() > 100:
            raise ValueError('逐面角 UV 无效')
    if 'colors' in arrays:
        color = arrays['colors']
        if color.shape not in {(nv, 3), (nv, 4)} or color.min() < 0 or color.max() > 1:
            raise ValueError('顶点色无效')
    if 'normals' in arrays:
        normal = arrays['normals']
        if normal.shape != (nf, 3, 3) or not np.allclose(np.linalg.norm(normal, axis=2), 1., rtol=0, atol=1e-3):
            raise ValueError('逐面角法线无效')


def array_digest(arrays):
    digest = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        value = np.ascontiguousarray(value)
        digest.update(json.dumps([key, value.dtype.str, value.shape], separators=(',', ':')).encode())
        digest.update(memoryview(value).cast('B'))
    return digest.hexdigest()


def mesh_digests(arrays, names):
    return dict(topology=array_digest({'faces': arrays['faces']}),
                geometry=array_digest({'vertices': arrays['vertices']}),
                uv=canonical_digest([names, array_digest({key: value for key, value in arrays.items() if key.startswith('uv_')})]))


def _file_entry(path, root):
    return dict(file=path.relative_to(root).as_posix(), size=path.stat().st_size, sha256=sha256(path))


def _checked_file(root, entry, limit):
    if not isinstance(entry, dict) or type(entry.get('size')) is not int or not 0 < entry['size'] <= limit:
        raise ValueError('资产文件大小无效')
    path = relative_file(root, entry.get('file'))
    if not path.is_file() or path.stat().st_size != entry['size'] or sha256(path) != entry.get('sha256'):
        raise ValueError('资产文件 hash 不匹配')
    return path


def png_dimensions(path):
    if not 0 < Path(path).stat().st_size <= TEXTURE_BYTES:
        raise ValueError('纹理文件超出预算')
    with no_links(path).open('rb') as stream:
        header = stream.read(33)
    if (len(header) != 33 or header[:8] != b'\x89PNG\r\n\x1a\n'
            or header[8:16] != b'\0\0\0\rIHDR'):
        raise ValueError('外观文件必须是 PNG')
    import zlib
    if zlib.crc32(header[12:29]) != struct.unpack('>I', header[29:33])[0]:
        raise ValueError('PNG header 校验失败')
    width, height, bits, color, compression, filtering, interlace = struct.unpack('>IIBBBBB', header[16:29])
    if (min(width, height) < 1 or width * height > MAX_PIXELS or bits not in (8, 16)
            or color not in (0, 2, 4, 6) or compression or filtering or interlace not in (0, 1)):
        raise ValueError('PNG 解码尺寸或格式超出预算')
    return width, height


def _materials(materials, resources, uv_names):
    if not isinstance(materials, list) or not 0 < len(materials) <= 64:
        raise ValueError('材质数量无效')
    for material in materials:
        if not isinstance(material, dict):
            raise ValueError('材质参数无效')
        if type(material.get('vertex_color', False)) is not bool:
            raise ValueError('顶点色参数无效')
        for key, default, count, maximum in [('base_color', [1., 1., 1., 1.], 4, 1.),
                ('roughness', .5, 1, 1.), ('metallic', 0., 1, 1.), ('normal_strength', 1., 1, 10.)]:
            values = material.get(key, default)
            values = [values] if count == 1 else values
            if (not isinstance(values, (list, tuple)) or len(values) != count
                    or any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= maximum for v in values)):
                raise ValueError('材质常数无效：' + key)
        textures = material.get('textures', {})
        if not isinstance(textures, dict) or set(textures) - {'base_color', 'alpha', 'roughness', 'metallic', 'normal'}:
            raise ValueError('材质通道无效')
        for channel, slot in textures.items():
            if (not isinstance(slot, dict) or slot.get('resource') not in resources
                    or slot.get('uv_set') not in uv_names
                    or slot.get('color_space') != ('sRGB' if channel == 'base_color' else 'Non-Color')
                    or slot.get('sampling', 'Linear') not in {'Linear', 'Closest'}):
                raise ValueError('贴图资源、UV 集或色彩空间无效')
            if channel == 'normal' and (slot.get('space') not in {'OBJECT', 'TANGENT'}
                    or slot.get('convention') not in {'OpenGL', 'DirectX'}
                    or slot.get('space') == 'TANGENT' and slot.get('basis') != 'MikkTSpace'):
                raise ValueError('法线约定无效')


def write_asset(destination, *, source, working, materials, provenance, resources=None,
                asset_id=None, parent_revision_id=None, job_id=None, coordinates=None,
                source_materials=None, cancel=lambda: False):
    """Publish a new complete directory; never replace an existing revision."""
    final = no_links(destination)
    if final.exists():
        raise FileExistsError(str(final))
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = final.with_name('.' + final.name + '.' + uuid.uuid4().hex + '.part')
    staging.mkdir()
    try:
        source_materials = materials if source_materials is None else source_materials
        info = dict(schema={'major': 2, 'minor': 1}, kind='generate' if working is not None else 'generate-source',
                    working_mesh=None, source_materials=deepcopy(source_materials), asset_id=asset_id or str(uuid.uuid4()),
                    revision_id=str(uuid.uuid4()), parent_revision_id=parent_revision_id,
                    job_id=job_id, provenance={**dict(input_file_sha256=None, input_pixels_sha256=None,
                        preprocessing=None, crop=None, code_revision=None, model_revision=None,
                        model_sha256=None, requested_params={}, effective_params={}), **deepcopy(provenance)},
                    coordinates=coordinates or dict(handedness='right', axes='x-right,y-up,z-towards-viewer',
                        units='unknown', transform_chain=[]), resources={}, materials=deepcopy(materials))
        total_decoded = total_files = 0
        written = {}
        mesh_arrays = {}
        for label, value, is_source in [('source_mesh', source, True), ('working_mesh', working, False)]:
            if value is None and not is_source:
                continue
            arrays, names, attrs = _flatten(value)
            _validate_arrays(arrays, names, attrs, len(source_materials if is_source else materials), is_source)
            arrays = {key: np.ascontiguousarray(array, dtype='<f4' if array.dtype.kind == 'f' else '<i4')
                      for key, array in arrays.items()}
            identity = array_digest(arrays)
            if identity not in written:
                total_decoded += sum(array.nbytes for array in arrays.values())
                if total_decoded > DECODED_BYTES:
                    raise ValueError('资产解码总量超出预算')
                target = staging / (identity + '.npz')
                with target.open('xb') as stream:
                    np.savez_compressed(stream, **arrays)
                    stream.flush(); os.fsync(stream.fileno())
                if target.stat().st_size > ARCHIVE_BYTES:
                    raise ValueError('网格压缩文件超出预算')
                written[identity] = _file_entry(target, staging)
                total_files += target.stat().st_size
            info[label] = dict(written[identity], uv_sets=names, attributes=attrs,
                               digests=mesh_digests(arrays, names))
            mesh_arrays[label] = arrays
        texture_bytes = 0
        for name, path in (resources or {}).items():
            if not isinstance(name, str) or not 0 < len(name) <= 128:
                raise ValueError('外观资源名称无效')
            path = no_links(path)
            size = path.stat().st_size
            dimensions = png_dimensions(path)
            texture_bytes += size
            if texture_bytes > TEXTURES_BYTES:
                raise ValueError('纹理总量超出预算')
            digest = sha256(path)
            target = staging / (digest + '.png')
            if not target.exists():
                shutil.copyfile(path, target)
                total_files += size
            if sha256(target) != digest:
                raise ValueError('复制期间纹理改变')
            info['resources'][name] = dict(_file_entry(target, staging), dimensions=list(dimensions))
        _materials(source_materials, info['resources'], info['source_mesh']['uv_sets'])
        selected = 'working_mesh' if working is not None else 'source_mesh'
        _materials(materials, info['resources'], info[selected]['uv_sets'])
        if total_files > ASSET_BYTES:
            raise ValueError('资产文件总量超出预算')
        info['digests'] = dict(info[selected]['digests'], texture=canonical_digest([
            info['resources'], info['materials'], array_digest({key: value for key, value in mesh_arrays[selected].items()
                                                              if key in {'colors', 'material_indices'}})]))
        info['decoded_bytes'] = total_decoded
        content = json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
        if len(content) > 1024 * 1024:
            raise ValueError('资产 manifest 超出预算')
        if cancel():
            raise InterruptedError('资产发布已取消')
        with (staging / 'manifest.json').open('xb') as stream:
            stream.write(content); stream.flush(); os.fsync(stream.fileno())
        read_stage(staging / 'manifest.json')
        if cancel():
            raise InterruptedError('资产发布已取消')
        staging.rename(final)
        return final / 'manifest.json'
    finally:
        # Only this call's unique unpublished staging directory is disposable.
        if staging.exists():
            no_links(staging)
            shutil.rmtree(staging)


def read_asset(manifest):
    try:
        return _read_asset(manifest)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError('Mesh Asset 字段无效') from exc


def read_stage(manifest):
    """Read a committed pipeline artifact, including a non-importable source."""
    try:
        return _read_asset(manifest, allow_source=True)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError('Mesh Asset 阶段字段无效') from exc


def _read_asset(manifest, allow_source=False):
    path = no_links(manifest)
    info = json_file(path)
    schema = info.get('schema')
    if (not isinstance(schema, dict) or type(schema.get('major')) is not int or schema['major'] != 2
            or type(schema.get('minor')) is not int or schema['minor'] < 0
            or info.get('kind') not in {'generate', 'generate-source'}):
        raise ValueError('Mesh Asset 版本无效')
    source_only = info['kind'] == 'generate-source'
    if source_only and (not allow_source or info.get('working_mesh') is not None):
        raise ValueError('资产尚无可导入的工作网格')
    for key in ('asset_id', 'revision_id'):
        if str(uuid.UUID(info[key])) != info[key]:
            raise ValueError('资产身份无效')
    if info.get('parent_revision_id') is not None:
        uuid.UUID(info['parent_revision_id'])
    if not isinstance(info.get('provenance'), dict) or not isinstance(info.get('coordinates'), dict):
        raise ValueError('资产来源或坐标约定无效')
    resources, materials = info.get('resources'), info.get('materials')
    if not isinstance(resources, dict) or len(resources) > 128:
        raise ValueError('资产外观依赖无效')
    selected = 'source_mesh' if source_only else 'working_mesh'
    source_materials = info.get('source_materials', materials)
    _materials(source_materials, resources, info['source_mesh']['uv_sets'])
    _materials(materials, resources, info[selected]['uv_sets'])
    textures_size = 0
    file_sizes, meshes, decoded = {}, {}, {}
    for name, entry in resources.items():
        texture = _checked_file(path.parent, entry, TEXTURE_BYTES)
        if list(png_dimensions(texture)) != entry.get('dimensions'):
            raise ValueError('纹理尺寸不匹配')
        textures_size += entry['size']
        if textures_size > TEXTURES_BYTES:
            raise ValueError('纹理总量超出预算')
        file_sizes[entry['file']] = entry['size']
    for label in (('source_mesh',) if source_only else ('source_mesh', 'working_mesh')):
        entry = info[label]
        mesh = _checked_file(path.parent, entry, ARCHIVE_BYTES)
        rules = _mesh_rules(entry['uv_sets'], label == 'source_mesh', entry['attributes'])
        _, size = inspect_npz(mesh, rules)
        decoded[entry['file']] = size
        file_sizes[entry['file']] = entry['size']
        meshes[label] = mesh, rules
    if sum(decoded.values()) > DECODED_BYTES or sum(file_sizes.values()) > ASSET_BYTES:
        raise ValueError('资产总量超出预算')
    result = dict(info)
    loaded = {}
    for label, (mesh, rules) in meshes.items():
        entry = info[label]
        if mesh not in loaded:
            loaded[mesh] = read_npz(mesh, rules)
        arrays = loaded[mesh]
        names = entry['uv_sets']
        _validate_arrays(arrays, names, entry['attributes'],
                         len(source_materials if label == 'source_mesh' else materials), label == 'source_mesh')
        if mesh_digests(arrays, names) != entry['digests']:
            raise ValueError('网格摘要不匹配')
        result['source' if label == 'source_mesh' else 'working'] = {
            **{key: value for key, value in arrays.items() if not key.startswith('uv_')},
            'uv_sets': {name: arrays[f'uv_{i}'] for i, name in enumerate(names)}}
    working = loaded[meshes[selected][0]]
    digests = dict(info[selected]['digests'], texture=canonical_digest([resources, materials,
        array_digest({key: value for key, value in working.items() if key in {'colors', 'material_indices'}})]))
    if digests != info.get('digests'):
        raise ValueError('外观或网格摘要不匹配')
    return result
