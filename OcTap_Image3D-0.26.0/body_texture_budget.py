"""Bound initial body-atlas work by the selected visible source area."""
import math
import copy

import numpy as np


def atlas_budget(source_size, mask, *, full_resolution=False, face_count=0, chart_padding=3,
                 shared_projection=False):
    width, height = map(int, source_size)
    mask = np.asarray(mask, dtype=bool)
    if min(width, height) < 1 or mask.ndim != 2 or not mask.size or not mask.any():
        raise ValueError('体块贴图没有有效可见区域')
    fraction = float(np.count_nonzero(mask) / mask.size)
    visible_pixels = width * height * fraction
    if full_resolution:
        return dict(policy='explicit-full-v1', source_size=[width, height],
                    working_size=[width, height], max_atlas_side=4096,
                    visible_fraction=fraction, visible_source_pixels=round(visible_pixels),
                    progressive=False)
    # Several packed surface charts reuse the observed source. A fourfold area
    # allowance retains useful detail without scaling work with unseen pixels.
    atlas_side = 512 if visible_pixels <= 65536 else 1024
    # Every face has a separate chart whose padding cannot shrink with density.
    # A narrow silhouette can have thousands of faces despite few visible source
    # pixels. Reserve four interior samples plus the actual packing padding per
    # chart; this leaves room above the packer's hard two-sample minimum.
    # Ordinary meshes retain their visible-area budget. Only topology that
    # cannot fit that preview raises the cap, still bounded by the full budget.
    if type(face_count) is not int or not 0 <= face_count <= 65536:
        raise ValueError('体块贴图面数无效')
    if type(chart_padding) is not int or not 0 <= chart_padding <= 16:
        raise ValueError('体块贴图边距无效')
    minimum_side = math.ceil(math.sqrt(face_count)) * (4 + 2 * chart_padding)
    capacity_side = 2 ** math.ceil(math.log2(max(1, minimum_side)))
    atlas_side = max(atlas_side, min(4096, capacity_side))
    if shared_projection:
        atlas_side = min(4096, max(2048, atlas_side*2))
    # Small selections receive more source samples; all cases stay bounded.
    source_side = min(2048, max(1024, int(math.ceil(512 / math.sqrt(fraction)))))
    ratio = min(1., source_side / max(width, height))
    return dict(policy='visible-area-v3' if shared_projection else 'visible-area-v2', source_size=[width, height],
                working_size=[max(1, round(width * ratio)), max(1, round(height * ratio))],
                max_atlas_side=atlas_side, visible_fraction=fraction,
                visible_source_pixels=round(visible_pixels), face_count=face_count,
                chart_padding=chart_padding, shared_projection=bool(shared_projection), progressive=False)


def bounded_source(pixels, working_size):
    """Bilinear center samples; returns a copy so the full RNA buffer can die."""
    source = np.asarray(pixels, dtype=np.float32)
    height, width = source.shape[:2]
    out_width, out_height = map(int, working_size)
    if (width, height) == (out_width, out_height):
        return source
    xs = np.clip((np.arange(out_width) + .5) * width / out_width - .5, 0, width - 1)
    ys = np.clip((np.arange(out_height) + .5) * height / out_height - .5, 0, height - 1)
    xa, ya = xs.astype(np.int32), ys.astype(np.int32)
    xb, yb = np.minimum(xa + 1, width - 1), np.minimum(ya + 1, height - 1)
    fx, fy = (xs - xa).astype(np.float32), (ys - ya).astype(np.float32)
    result = np.empty((out_height, out_width, 4), np.float32)
    # Limit resampling temporaries independently of input and output sizes.
    for start in range(0, out_height, 64):
        stop = min(out_height, start + 64)
        lower = source[ya[start:stop, None], xa] * (1 - fx[None, :, None])
        lower += source[ya[start:stop, None], xb] * fx[None, :, None]
        upper = source[yb[start:stop, None], xa] * (1 - fx[None, :, None])
        upper += source[yb[start:stop, None], xb] * fx[None, :, None]
        result[start:stop] = lower * (1 - fy[start:stop, None, None]) + upper * fy[start:stop, None, None]
    return result


_LAYOUT_ATOMS = frozenset((str, bytes, int, float, bool, complex, type(None)))


def clone_layout(value, _memo=None):
    """Clone plain atlas recipes quickly without sharing mutable cached values.

    Atomic values are immutable. Exact built-in containers and numeric arrays
    avoid deepcopy's repeated dispatch/memo work for each scalar; subclasses,
    object arrays and other objects retain deepcopy semantics. Container memo
    entries preserve shared references and cycles, rather than aliasing callers.
    """
    kind = type(value)
    if kind in _LAYOUT_ATOMS:
        return value
    memo = {} if _memo is None else _memo
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if kind is dict:
        result = {}
        memo[identity] = result
        for key, item in value.items():
            copied_key = key if type(key) in _LAYOUT_ATOMS else clone_layout(key,memo)
            result[copied_key] = item if type(item) in _LAYOUT_ATOMS else clone_layout(item,memo)
        return result
    if kind is list:
        result = []
        memo[identity] = result
        result.extend(item if type(item) in _LAYOUT_ATOMS else clone_layout(item,memo) for item in value)
        return result
    if kind is tuple:
        items = [item if type(item) in _LAYOUT_ATOMS else clone_layout(item,memo) for item in value]
        # A tuple->list->tuple cycle may have populated its memo recursively.
        if identity in memo:return memo[identity]
        result = tuple(items)
        memo[identity] = result
        return result
    if kind is np.ndarray and not value.dtype.hasobject:
        result = value.copy()
        memo[identity] = result
        return result
    return copy.deepcopy(value,memo)
