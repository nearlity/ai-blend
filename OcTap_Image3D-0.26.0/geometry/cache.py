"""Process-local, content-addressed NumPy results; never stores Blender IDs."""
from collections import OrderedDict
import hashlib
import sys
import time

import numpy as np

MAX_BYTES = 32 * 1024 * 1024
MAX_ENTRIES = 8
MAX_INPUT_BYTES = 128 * 1024 * 1024
_entries = OrderedDict()
_bytes = 0
_warmed = False


def array_key(namespace, arrays, parameters=()):
    """Read complete current bytes, including shape/dtype; oversized inputs miss.

    BLAKE2b is only an in-memory lookup identity. Persistent source, task and
    package SHA256 identities are independent and remain unchanged.
    """
    values = [None if value is None else np.asarray(value) for value in arrays]
    if any(value is not None and (value.dtype.hasobject or value.nbytes > MAX_INPUT_BYTES
           or (not value.flags.c_contiguous and value.nbytes > MAX_BYTES))
           for value in values):
        return None
    # Contiguous existing image buffers are hashed through a zero-copy view;
    # retained results still obey MAX_BYTES. A strided copy has its own bound.
    if sum(value.nbytes for value in values if value is not None) > MAX_INPUT_BYTES:
        return None
    digest = hashlib.blake2b(digest_size=32)
    digest.update(repr((namespace, parameters)).encode('utf-8'))
    for value in values:
        if value is None:
            digest.update(b'none')
        else:
            value = np.ascontiguousarray(value)
            digest.update(repr((value.shape, value.dtype.str)).encode('ascii'))
            digest.update(memoryview(value).cast('B'))
    return namespace, digest.digest()


def _copy(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_copy(item) for item in value)
    if value is None or isinstance(value, (str, bytes, bool, int, float, np.generic)):
        return value
    raise TypeError('Geometry caches only store plain values and arrays')


def _size(value):
    # Count each retained occurrence just as _copy does. Faces contain many
    # scalar indices; avoiding recursive Python dispatch reduces accounting
    # overhead without estimating sizes or weakening the memory budget.
    pending = [value]
    total = 0
    float_size = sys.getsizeof(0.)
    while pending:
        current = pending.pop()
        kind = type(current)
        if kind is int:
            # Python integers can have different storage widths.
            total += sys.getsizeof(current)
        elif kind is float:
            total += float_size
        elif kind is tuple or kind is list:
            total += sys.getsizeof(current)
            pending.extend(current)
        elif isinstance(current, np.ndarray):
            total += current.nbytes + 128
        elif isinstance(current, dict):
            total += sys.getsizeof(current)
            pending.extend(current.keys()); pending.extend(current.values())
        elif isinstance(current, (tuple, list)):
            total += sys.getsizeof(current)
            pending.extend(current)
        else:
            total += sys.getsizeof(current)
    return total


def analysis_key(namespace, alpha, path, guidance, parameters):
    values = guidance.get('values') if isinstance(guidance, dict) else guidance
    crop = guidance.get('crop', (0., 0., 1., 1.)) if isinstance(guidance, dict) else None
    intermediate = guidance.get('intermediate_shape') if isinstance(guidance, dict) else None
    try:
        return array_key(namespace, (alpha, path, values), (parameters, crop, intermediate))
    except (TypeError, ValueError):
        # Preserve the public geometry routine's established validation errors.
        return None


def get(key):
    entry = _entries.get(key) if key is not None else None
    if entry is None:
        return None
    _entries.move_to_end(key)
    return _copy(entry[0])


def put(key, value):
    global _bytes
    if key is None:
        return
    size = _size(value) + 256  # bounded key/tuple bookkeeping in addition to arrays
    if size > MAX_BYTES:
        return
    previous = _entries.pop(key, None)
    if previous is not None:
        _bytes -= previous[1]
    while _entries and (len(_entries) >= MAX_ENTRIES or _bytes + size > MAX_BYTES):
        _, (_, retired) = _entries.popitem(last=False)
        _bytes -= retired
    _entries[key] = (_copy(value), size)
    _bytes += size


def clear_geometry_cache():
    global _bytes
    _entries.clear()
    _bytes = 0


def cache_info():
    return dict(entries=len(_entries), bytes=_bytes, max_entries=MAX_ENTRIES, max_bytes=MAX_BYTES)


def prepare_alpha(alpha, guidance=None, *, max_side=1024, threshold=.1, refine_edges=True):
    """Optional array-only precompute; callers must capture current image bytes.

    The regular geometry functions repeat complete-content lookup on commit.
    This helper does not trust an image pointer, is_dirty flag or external key.
    """
    from .cutout import area_downsample
    result = area_downsample(alpha, max_side)
    if refine_edges:
        from .image_features import refine_alpha
        result = refine_alpha(result, guidance, threshold=threshold)
    return result


def warm_geometry():
    """Run small pure kernels once; no scenes, images, materials, timers or AI.

    This only warms CPU code. It neither compiles viewport shaders nor promises
    a cold display deadline. Existing content caches are not cleared/populated.
    """
    global _warmed
    started = time.perf_counter()
    if _warmed:
        return dict(warmed=False, seconds=0.)
    from .cutout import _area_resize_axis, rasterize_path
    from .image_features import box_mean
    grid = np.arange(32 * 48, dtype=np.float32).reshape(32, 48) / (32 * 48)
    _area_resize_axis(grid, 16, 0)
    rasterize_path(((0., 0.), (1., 0.), (1., 1.), (0., 1.)), 32, 32)
    box_mean(grid, 2)
    np.linalg.eigh(np.array(((2., .1), (.1, 1.))))
    _warmed = True
    return dict(warmed=True, seconds=time.perf_counter() - started)
