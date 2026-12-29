"""Versioned, bounded Motion v1 storage. This module has no Blender dependency.

``make_metadata`` creates an in-memory document; only ``write_asset`` fills the
archive checksum. Files on disk always require both reference and archive hashes.
All array positions and reference orientations are in canonical coordinates.
``source_to_canonical`` describes p_c = Q * (scale_to_m * p_source - origin_m).
The origin is in source world axes expressed in meters; the scale converts source
world position units to meters. Reference orientations use Q * R_source_reference.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

import numpy as np


SCHEMA_VERSION = '1.0.0'
SKELETON_ID = 'octap-human52-v1'
JOINTS = (
    'hips', 'spine', 'chest', 'upper_chest', 'neck', 'head',
    'left_shoulder', 'left_upper_arm', 'left_forearm', 'left_hand',
    'right_shoulder', 'right_upper_arm', 'right_forearm', 'right_hand',
    'left_thigh', 'left_shin', 'left_foot', 'left_toe',
    'right_thigh', 'right_shin', 'right_foot', 'right_toe',
) + tuple(f'{side}_{finger}_{index}' for side in ('left', 'right')
          for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')
          for index in (1, 2, 3))
PARENTS = (-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12,
           0, 14, 15, 16, 0, 18, 19, 20) + tuple(
    (9 if side == 0 else 13) if segment == 0 else 22 + side * 15 + finger * 3 + segment - 1
    for side in range(2) for finger in range(5) for segment in range(3))
COORDINATES = {'handedness': 'right', 'up': '+Z', 'forward': '-Y',
               'left': '+X', 'length_unit': 'meter', 'time_unit': 'second'}
ROTATION_CONVENTION = {'action': 'active', 'vectors': 'column', 'quaternion': 'wxyz',
                       'delta': 'reference_to_pose_world_in_canonical'}
MAX_FRAMES = 36000
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_NPY_HEADER_BYTES = 10000
_HASH = re.compile(r'^[0-9a-f]{64}$')
_REFERENCE_FIELDS = ('reference_positions_m', 'reference_world_quat', 'reference_valid')


def _spec(frames):
    return {
        'timestamps_s': ('float64', (frames,)),
        'delta_world_quat': ('float32', (frames, 52, 4)),
        'rotation_valid': ('bool', (frames, 52)),
        'root_position_m': ('float32', (frames, 3)),
        'root_valid': ('bool', (frames,)),
        'reference_positions_m': ('float32', (52, 3)),
        'reference_world_quat': ('float32', (52, 4)),
        'reference_valid': ('bool', (52,)),
        'confidence': ('float32', (frames, 52)),
        'confidence_valid': ('bool', (frames, 52)),
        'foot_contacts': ('int8', (frames, 4)),
        'foot_anchors_m': ('float32', (frames, 4, 3)),
        'foot_anchor_valid': ('bool', (frames, 4)),
    }


def _json_bytes(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError('Metadata must contain finite JSON values') from exc


def reference_hash(arrays):
    """Bind source reference geometry, orientations and validity to fixed semantics."""
    digest = hashlib.sha256(_json_bytes({'joints': JOINTS, 'parents': PARENTS}))
    for name in _REFERENCE_FIELDS:
        value = arrays[name]
        if not isinstance(value, np.ndarray) or value.dtype.hasobject:
            raise ValueError(f'{name}: a numeric ndarray is required')
        digest.update(_json_bytes([name, value.dtype.str, value.shape]))
        digest.update(value.tobytes(order='C'))
    return digest.hexdigest()


def make_metadata(arrays, *, source=None, producer=None, source_to_canonical=None,
                  timing=None, processing=None, coverage=None):
    """Create metadata without mutating input arrays; callers provide provenance.

    Unknown source facts stay ``unknown``. Explicit uniform timing is verified
    against every timestamp. A single frame uses ``sampling='single'``.
    """
    source_doc = {'sha256': 'unknown', 'type': 'unknown', 'take': 'unknown', 'importer': 'unknown'}
    source_doc.update(source or {})
    producer_doc = {'adapter': 'unknown', 'version': 'unknown'}
    producer_doc.update(producer or {})
    transform = {'origin_m': [0.0, 0.0, 0.0], 'scale_to_m': 1.0,
                 'rotation_wxyz': [1.0, 0.0, 0.0, 0.0],
                 'object_transform_baked': True, 'parent_transform_baked': True}
    transform.update(source_to_canonical or {})
    timing_doc = {'sampling': 'single' if len(arrays['timestamps_s']) == 1 else 'variable',
                  'fps_num': None, 'fps_den': None, 'source_start_s': 0.0}
    timing_doc.update(timing or {})
    return copy.deepcopy({
        'schema_version': SCHEMA_VERSION, 'skeleton_id': SKELETON_ID,
        'source': source_doc, 'producer': producer_doc,
        'coordinates': COORDINATES, 'rotation_convention': ROTATION_CONVENTION,
        'joints': list(JOINTS), 'parents': list(PARENTS),
        'reference_hash': reference_hash(arrays), 'source_to_canonical': transform,
        'timing': timing_doc, 'processing': processing or {}, 'coverage': coverage or {},
        'npz_sha256': None,
    })


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _validate_metadata(metadata):
    if not isinstance(metadata, dict):
        raise ValueError('Metadata must be an object')
    if len(_json_bytes(metadata)) > MAX_JSON_BYTES:
        raise ValueError('Metadata exceeds size limit')
    if metadata.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported Motion schema version')
    if metadata.get('skeleton_id') != SKELETON_ID:
        raise ValueError('Unsupported skeleton semantics')
    if not isinstance(metadata.get('parents'), list) or any(type(p) is not int for p in metadata['parents']):
        raise ValueError('parents: integer indices are required')
    for key, expected in (('joints', list(JOINTS)), ('parents', list(PARENTS)),
                          ('coordinates', COORDINATES), ('rotation_convention', ROTATION_CONVENTION)):
        if metadata.get(key) != expected:
            raise ValueError(f'{key}: incompatible Motion convention')
    for key in ('source', 'producer', 'source_to_canonical', 'timing', 'processing', 'coverage'):
        if not isinstance(metadata.get(key), dict):
            raise ValueError(f'{key}: an object is required')
    for key in ('sha256', 'type', 'take', 'importer'):
        if not isinstance(metadata['source'].get(key), str) or not metadata['source'][key]:
            raise ValueError(f'source.{key}: a string or unknown is required')
    source_hash = metadata['source']['sha256']
    if source_hash != 'unknown' and not _HASH.fullmatch(source_hash):
        raise ValueError('Invalid source SHA-256')
    for key in ('adapter', 'version'):
        if not isinstance(metadata['producer'].get(key), str) or not metadata['producer'][key]:
            raise ValueError(f'producer.{key}: a string or unknown is required')
    for key in ('reference_hash', 'npz_sha256'):
        value = metadata.get(key)
        if key == 'npz_sha256' and value is None and key in metadata:
            continue  # In-memory assets are not serialized yet.
        if not isinstance(value, str) or not _HASH.fullmatch(value):
            raise ValueError(f'{key}: expected SHA-256')
    transform = metadata['source_to_canonical']
    origin, rotation = transform.get('origin_m'), transform.get('rotation_wxyz')
    if not isinstance(origin, list) or len(origin) != 3 or not all(_number(v) for v in origin):
        raise ValueError('source_to_canonical.origin_m must have three finite numbers')
    if not isinstance(rotation, list) or len(rotation) != 4 or not all(_number(v) for v in rotation):
        raise ValueError('source_to_canonical.rotation_wxyz must have four finite numbers')
    if abs(sum(v * v for v in rotation) - 1.0) > 2e-4:
        raise ValueError('Source conversion quaternion must be normalized')
    scale = transform.get('scale_to_m')
    if not _number(scale) or scale <= 0:
        raise ValueError('Source unit scale must be positive and finite')
    for key in ('object_transform_baked', 'parent_transform_baked'):
        if type(transform.get(key)) is not bool:
            raise ValueError(f'source_to_canonical.{key} must be boolean')
    timing = metadata['timing']
    if timing.get('sampling') not in ('single', 'uniform', 'variable'):
        raise ValueError('Unsupported timing sampling mode')
    if not _number(timing.get('source_start_s')):
        raise ValueError('Source start time must be finite')
    if timing['sampling'] == 'uniform':
        if any(type(timing.get(k)) is not int or timing[k] <= 0 for k in ('fps_num', 'fps_den')):
            raise ValueError('Uniform timing requires a positive rational FPS')
    elif timing.get('fps_num') is not None or timing.get('fps_den') is not None:
        raise ValueError('Single/variable timing must not claim a constant FPS')


def validate_asset(metadata, arrays):
    """Validate an in-memory asset. Raises ValueError; never changes the inputs."""
    _validate_metadata(metadata)
    if not isinstance(arrays, dict) or not isinstance(arrays.get('timestamps_s'), np.ndarray):
        raise ValueError('Arrays must contain timestamps_s ndarray')
    times = arrays['timestamps_s']
    if times.ndim != 1 or not 1 <= len(times) <= MAX_FRAMES:
        raise ValueError('Invalid or excessive frame count')
    frames = len(times)
    spec = _spec(frames)
    optional = {'joints_world_m': ('float32', (frames, 52, 3))}
    if set(arrays) - set(spec) - set(optional) or set(spec) - set(arrays):
        raise ValueError('Missing or unsupported array fields')
    total = 0
    for key, value in arrays.items():
        dtype, shape = (spec | optional)[key]
        if not isinstance(value, np.ndarray) or value.dtype != np.dtype(dtype) or value.shape != shape:
            raise ValueError(f'{key}: expected {dtype}{shape}')
        total += value.nbytes
        if total > MAX_UNCOMPRESSED_BYTES:
            raise ValueError('Array data exceeds size limit')
        if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
            raise ValueError(f'{key}: nonfinite values are forbidden, including masked entries')
    if times[0] != 0 or (frames > 1 and not np.all(np.diff(times) > 0)):
        raise ValueError('Timestamps must start at zero and strictly increase')
    timing = metadata['timing']
    if (timing['sampling'] == 'single') != (frames == 1):
        raise ValueError('Single sampling requires exactly one frame')
    if timing['sampling'] == 'uniform':
        step = timing['fps_den'] / timing['fps_num']
        if not np.allclose(np.diff(times), step, rtol=1e-7, atol=1e-10):
            raise ValueError('Timestamps disagree with declared FPS')
    identity = np.array([1, 0, 0, 0], dtype=np.float32)
    for key, mask_key in (('delta_world_quat', 'rotation_valid'), ('reference_world_quat', 'reference_valid')):
        quats, valid = arrays[key], arrays[mask_key]
        if not np.allclose(np.linalg.norm(quats, axis=-1), 1.0, rtol=0, atol=1e-4):
            raise ValueError(f'{key}: quaternions must be normalized')
        if not np.allclose(quats[~valid], identity, rtol=0, atol=1e-7):
            raise ValueError(f'{key}: invalid channels require identity placeholders')
    quats = arrays['delta_world_quat']
    adjacent_valid = arrays['rotation_valid'][1:] & arrays['rotation_valid'][:-1]
    dots = np.sum(quats[1:] * quats[:-1], axis=-1)
    if np.any(dots[adjacent_valid] < -1e-6):
        raise ValueError('Quaternion signs must be continuous between valid adjacent frames')
    if np.any(arrays['rotation_valid'] & ~arrays['reference_valid'][None, :]):
        raise ValueError('Valid rotations require valid reference joints')
    if arrays['root_valid'].any() and not arrays['reference_valid'][0]:
        raise ValueError('A valid root requires the hips reference')
    if not arrays['rotation_valid'].any() and not arrays['root_valid'].any():
        raise ValueError('Asset has no valid motion channels')
    for key, mask_key in (('root_position_m', 'root_valid'), ('reference_positions_m', 'reference_valid'),
                          ('confidence', 'confidence_valid'), ('foot_anchors_m', 'foot_anchor_valid')):
        if np.any(arrays[key][~arrays[mask_key]] != 0):
            raise ValueError(f'{key}: invalid channels require zero placeholders')
    if np.any((arrays['confidence'] < 0) | (arrays['confidence'] > 1)):
        raise ValueError('Confidence must lie between zero and one')
    if not np.isin(arrays['foot_contacts'], [-1, 0, 1]).all():
        raise ValueError('Foot contact states must be -1, 0 or 1')
    if np.any(arrays['foot_anchor_valid'] & (arrays['foot_contacts'] != 1)):
        raise ValueError('A foot anchor requires a known contact')
    if reference_hash(arrays) != metadata['reference_hash']:
        raise ValueError('Reference hash mismatch')


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_asset(directory, metadata, arrays):
    """Publish a new asset atomically. Never overwrite even an incomplete directory."""
    destination = Path(directory)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Asset destination already exists: {destination}')
    validate_asset(metadata, arrays)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{destination.name}-', dir=destination.parent))
    try:
        archive = temporary / 'motion.npz'
        np.savez_compressed(archive, **arrays)
        if archive.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError('Archive exceeds size limit')
        document = copy.deepcopy(metadata)
        document['npz_sha256'] = _file_hash(archive)
        raw = _json_bytes(document)
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError('Metadata exceeds size limit')
        with (temporary / 'motion.json').open('wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # Read back through the same bounded untrusted-input path before publication.
        read_asset(temporary)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f'Asset destination already exists: {destination}')
        temporary.rename(destination)
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate metadata key: {key}')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f'Nonfinite JSON constant: {value}')


def _inspect_archive(path):
    """Check ZIP declarations AND NPY headers before numpy can allocate arrays."""
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        allowed = set(_spec(1)) | {'joints_world_m'}
        names = [entry.filename for entry in entries]
        if len(entries) > len(allowed) or len(names) != len(set(names)):
            raise ValueError('Duplicate or excessive archive members')
        if any(name not in {key + '.npy' for key in allowed} for name in names):
            raise ValueError('Unsupported archive member')
        if sum(entry.file_size for entry in entries) > MAX_UNCOMPRESSED_BYTES:
            raise ValueError('Uncompressed archive exceeds size limit')
        headers = {}
        for entry in entries:
            if entry.flag_bits & 1 or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError('Encrypted or unsupported archive compression')
            with archive.open(entry) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=MAX_NPY_HEADER_BYTES)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=MAX_NPY_HEADER_BYTES)
                else:
                    raise ValueError('Unsupported NPY header version')
                if dtype.hasobject or not shape or any(type(x) is not int or x < 1 for x in shape):
                    raise ValueError('Invalid NPY array header')
                size = math.prod(shape) * dtype.itemsize
                if size > MAX_UNCOMPRESSED_BYTES or stream.tell() + size != entry.file_size:
                    raise ValueError('NPY allocation or declared size is invalid')
                headers[entry.filename[:-4]] = (dtype, shape)
        times = headers.get('timestamps_s')
        if times is None or len(times[1]) != 1 or not 1 <= times[1][0] <= MAX_FRAMES:
            raise ValueError('Invalid timestamp header')
        frames = times[1][0]
        spec = _spec(frames)
        if set(spec) - set(headers):
            raise ValueError('Required arrays are missing')
        spec['joints_world_m'] = ('float32', (frames, 52, 3))
        for key, (dtype, shape) in headers.items():
            wanted_dtype, wanted_shape = spec[key]
            if dtype != np.dtype(wanted_dtype) or shape != wanted_shape:
                raise ValueError(f'{key}: incompatible array header')


def read_asset(directory):
    """Read a verified asset with bounded JSON, decompression and array allocation."""
    folder = Path(directory)
    document_path, archive = folder / 'motion.json', folder / 'motion.npz'
    if any(path.is_symlink() or not path.is_file() for path in (document_path, archive)):
        raise ValueError('Asset requires regular motion.json and motion.npz files')
    if document_path.stat().st_size > MAX_JSON_BYTES or archive.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError('Asset exceeds file size limit')
    try:
        document = json.loads(document_path.read_text(encoding='utf-8'),
                              object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        _validate_metadata(document)
        if not isinstance(document['npz_sha256'], str) or _file_hash(archive) != document['npz_sha256']:
            raise ValueError('Archive hash mismatch')
        _inspect_archive(archive)
        with np.load(archive, allow_pickle=False, max_header_size=MAX_NPY_HEADER_BYTES) as data:
            arrays = {name: data[name] for name in data.files}
        validate_asset(document, arrays)
        return document, arrays
    except (OSError, EOFError, zipfile.BadZipFile, UnicodeError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError('Malformed Motion asset') from exc
