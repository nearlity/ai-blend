"""Small exact-content plan cache; source IDs and dirty flags are not keys."""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import numpy as np

_plans = OrderedDict()
MAX_ENTRIES = 4
MAX_BYTES = 1024*1024


def clear():
    _plans.clear()


def content_key(path, *, alpha, rgb_preview, image_size, explicit_corners,
                rgb_rect, depth_payload, require_depth):
    digest = hashlib.sha256()
    for value in (path, image_size, rgb_rect, alpha, rgb_preview,
                  *((depth_payload or {}).get(key) for key in ('raw_z', 'valid', 'intrinsics', 'crop_uv'))):
        if value is None:
            digest.update(b'none\0')
            continue
        array = np.asarray(value)
        if array.dtype.hasobject or array.nbytes > 256*1024*1024:
            return None
        digest.update(repr((array.dtype.str, array.shape)).encode('ascii'))
        digest.update(b'\0')
        digest.update(memoryview(np.ascontiguousarray(array)).cast('B'))
    digest.update(bytes((bool(explicit_corners), bool(require_depth))))
    return digest.digest()


def lookup(key):
    if key is None or key not in _plans:
        return None
    value, _ = _plans[key]
    _plans.move_to_end(key)
    return deepcopy(value)


def store(key, plan):
    if key is None or not plan.get('applied'):
        return
    size = len(json.dumps(plan, ensure_ascii=False).encode('utf-8'))
    if size > MAX_BYTES:
        return
    _plans[key] = deepcopy(plan), size
    _plans.move_to_end(key)
    while len(_plans) > MAX_ENTRIES or sum(size for _, size in _plans.values()) > MAX_BYTES:
        _plans.popitem(last=False)
