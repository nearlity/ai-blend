"""Uncompressed, bounded RGBA transport for depth; old PNG jobs stay readable."""
from pathlib import Path

MAX_PIXELS = 16_777_216
FORMAT = 'rgba-u8-npy-v1'


def encode_pixels(pixels):
    """Blender bottom-left sRGB/Non-Color samples to top-left RGBA bytes."""
    import io
    import numpy as np
    values = np.asarray(pixels)
    if values.ndim != 3 or values.shape[2] != 4 or not 0 < values.shape[0] * values.shape[1] <= MAX_PIXELS:
        raise ValueError('深度输入尺寸无效或超过预算')
    if not np.isfinite(values).all():
        raise ValueError('深度输入含非有限像素')
    rgba = np.ascontiguousarray(np.clip(np.rint(values[::-1] * 255.), 0, 255), dtype=np.uint8)
    stream = io.BytesIO()
    np.save(stream, rgba, allow_pickle=False)
    return stream.getvalue()


def open_depth_image(source):
    """Return a Pillow image; NPY is only an internal non-executable pixel format."""
    import numpy as np
    from PIL import Image
    path = Path(source)
    if path.suffix.lower() != '.npy':
        return Image.open(path)
    if not 0 < path.stat().st_size <= MAX_PIXELS * 4 + 4096:
        raise ValueError('原数组输入超过预算')
    values = np.load(path, mmap_mode='r', allow_pickle=False, max_header_size=4096)
    try:
        if (values.dtype != np.uint8 or values.ndim != 3 or values.shape[2] != 4
                or not 0 < values.shape[0] * values.shape[1] <= MAX_PIXELS):
            raise ValueError('原数组输入必须为有界 RGBA uint8')
        return Image.fromarray(np.array(values, copy=True, order='C'))
    finally:
        mapping = getattr(values, '_mmap', None)
        if mapping is not None:
            mapping.close()
