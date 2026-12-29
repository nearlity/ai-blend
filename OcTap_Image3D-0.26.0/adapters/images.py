"""Read-only image validation and isolated Blender image loading."""

import hashlib
from array import array
from collections import OrderedDict
from pathlib import Path
import struct

import bpy


MAX_DIMENSION = 16384
MAX_PIXELS = 32 * 1024 * 1024
MAX_METADATA_BYTES = 1024 * 1024
_FINGERPRINTS = OrderedDict()
_FINGERPRINT_BYTES = 64 * 1024 * 1024


def image_fingerprint(image, *, refresh=False):
    """Content identity with a bounded cache, never metadata-only validation.

    Dirty can remain True while pixels change, and packed bytes can change at
    the same size. Read and compare the complete current bytes before reusing
    a digest. A commit can request refresh to recompute SHA256 unconditionally.
    Returned hashes retain the existing dirty/packed/file identity contract.
    """
    if image is None:
        raise ValueError('源图片不可用')
    dirty = bool(image.is_dirty)
    packed = image.packed_file
    if dirty:
        pixels = array('f', [0]) * len(image.pixels)
        image.pixels.foreach_get(pixels)
        raw = pixels.tobytes()
    elif packed:
        raw = bytes(packed.data)
    else:
        path = Path(bpy.path.abspath(image.filepath))
        if not path.is_file():
            raise ValueError('源图片缺失，请重新导入或打包')
        # A file-backed reference needs the same complete-byte comparison as
        # packed/dirty images. Bound the read; very large encoded files keep
        # the streaming path instead of retaining an unbounded snapshot.
        with path.open('rb') as stream:
            raw = stream.read(_FINGERPRINT_BYTES // 2 + 1)
        if len(raw) > _FINGERPRINT_BYTES // 2:
            return file_hash(path)
    pointer = image.as_pointer() if hasattr(image, 'as_pointer') else id(image)
    key = (pointer, getattr(image, 'session_uid', None), tuple(image.size), len(raw), dirty)
    cached = _FINGERPRINTS.get(key)
    if not refresh and cached is not None and cached[0] == raw:
        _FINGERPRINTS.move_to_end(key)
        return cached[1]
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) <= _FINGERPRINT_BYTES // 2:
        # Remove earlier versions of this image instead of retaining edit history.
        for old in [old for old in _FINGERPRINTS if old[0] == pointer]:
            del _FINGERPRINTS[old]
        _FINGERPRINTS[key] = (raw, digest)
        while len(_FINGERPRINTS) > 16 or sum(len(value[0]) for value in _FINGERPRINTS.values()) > _FINGERPRINT_BYTES:
            _FINGERPRINTS.popitem(last=False)
    return digest


def clear_fingerprint_cache():
    _FINGERPRINTS.clear()


def copy_pixels(src, dst):
    """Copy the float32 pixel buffer without allocating Python floats.

    Image metadata, update and packing stay with the caller. Validate before
    writing so a mismatched destination is never partially changed.
    """
    import numpy as np

    size = tuple(src.size)
    if size != tuple(dst.size) or src.channels != dst.channels:
        raise ValueError("图片尺寸或通道数不一致，无法复制像素")
    count = len(src.pixels)
    if len(size) != 2 or min(size) <= 0 or src.channels <= 0 or count == 0:
        raise ValueError("图片没有可复制的像素")
    if count != size[0] * size[1] * src.channels or len(dst.pixels) != count:
        raise ValueError("图片像素缓冲与尺寸不一致")
    buffer = np.empty(count, dtype=np.float32)
    src.pixels.foreach_get(buffer)
    dst.pixels.foreach_set(buffer)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _exact(stream, count):
    value = stream.read(count)
    if len(value) != count:
        raise ValueError("图片文件不完整或已损坏")
    return value


def _exif_orientation(data):
    """Orientation is optional; unusable metadata does not invalidate pixels.

    Container bounds, dimensions and Blender's actual decode are still checked
    by the importer. Never rewrite the original to repair its metadata.
    """
    try:
        return _read_exif_orientation(data)
    except (ValueError, struct.error):
        return 1


def _read_exif_orientation(data):
    if data.startswith(b"Exif\x00\x00"):
        data = data[6:]
    if len(data) < 8 or data[:2] not in (b"II", b"MM"):
        raise ValueError("图片 EXIF 方向信息无效，请重新导出图片")
    endian = "<" if data[:2] == b"II" else ">"
    if struct.unpack_from(endian + "H", data, 2)[0] != 42:
        raise ValueError("图片 EXIF 头无效")
    offset = struct.unpack_from(endian + "I", data, 4)[0]
    if offset < 8 or offset + 2 > len(data):
        raise ValueError("图片 EXIF 索引无效")
    count = struct.unpack_from(endian + "H", data, offset)[0]
    if count > 4096 or offset + 2 + 12 * count > len(data):
        raise ValueError("图片 EXIF 索引超出文件范围")
    for index in range(count):
        pos = offset + 2 + 12 * index
        tag, kind, length = struct.unpack_from(endian + "HHI", data, pos)
        if tag == 0x0112:
            # Some exporters store the scalar as BYTE/LONG rather than SHORT.
            scalar = {1: "B", 3: "H", 4: "I"}.get(kind)
            if scalar is None or length != 1:
                raise ValueError("图片 EXIF 方向字段无效")
            orientation = struct.unpack_from(endian + scalar, data, pos + 8)[0]
            if not 1 <= orientation <= 8:
                raise ValueError("图片 EXIF 方向必须为 1–8")
            return orientation
    return 1


def inspect_image(path):
    """Inspect the encoded dimensions before asking Blender to allocate pixels."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("当前仅支持 PNG 和 JPEG 图片")
    orientation = 1
    width = height = 0
    with path.open("rb") as stream:
        if suffix == ".png":
            if _exact(stream, 8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError("文件内容不是有效 PNG 图片")
            if _exact(stream, 8) != b"\x00\x00\x00\x0dIHDR":
                raise ValueError("PNG 缺少有效的尺寸头")
            width, height = struct.unpack(">II", _exact(stream, 8))
            _exact(stream, 9)  # Remaining IHDR fields and CRC.
            file_size = path.stat().st_size
            while stream.tell() < file_size:
                length, chunk = struct.unpack(">I4s", _exact(stream, 8))
                if length + 4 > file_size - stream.tell():
                    raise ValueError("PNG 数据块超出文件范围")
                if chunk == b"eXIf":
                    if length > MAX_METADATA_BYTES:
                        raise ValueError("PNG EXIF 信息超过上限")
                    orientation = _exif_orientation(_exact(stream, length))
                    _exact(stream, 4)
                else:
                    stream.seek(length + 4, 1)
                if chunk == b"IEND":
                    break
        else:
            if _exact(stream, 2) != b"\xff\xd8":
                raise ValueError("文件内容不是有效 JPEG 图片")
            for _ in range(65536):
                if _exact(stream, 1) != b"\xff":
                    raise ValueError("JPEG 数据块标记无效")
                marker = _exact(stream, 1)[0]
                while marker == 0xFF:
                    marker = _exact(stream, 1)[0]
                if marker in (0xDA, 0xD9):
                    break
                if marker == 0x01 or 0xD0 <= marker <= 0xD7:
                    continue
                length = struct.unpack(">H", _exact(stream, 2))[0] - 2
                if length < 0:
                    raise ValueError("JPEG 数据块长度无效")
                data = _exact(stream, length)
                if marker == 0xE1 and data.startswith(b"Exif\x00\x00"):
                    orientation = _exif_orientation(data)
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    if len(data) < 5:
                        raise ValueError("JPEG 尺寸头不完整")
                    height, width = struct.unpack_from(">HH", data, 1)
            else:
                raise ValueError("JPEG 数据块数量超出上限")
    if min(width, height) < 1:
        raise ValueError("图片宽高必须大于零")
    if max(width, height) > MAX_DIMENSION or width * height > MAX_PIXELS:
        raise ValueError("图片过大：单边不超过 16384 像素，总像素不超过 33554432")
    return width, height, orientation


def load_source_image(filepath, pack=True):
    path = Path(bpy.path.abspath(filepath)).expanduser().resolve()
    if not path.is_file():
        raise ValueError("图片文件不存在或不是普通文件")
    raw_width, raw_height, orientation = inspect_image(path)
    digest = file_hash(path)
    image = None
    try:
        image = bpy.data.images.load(str(path), check_existing=False)
        image["isb_owned_image"] = True
        if tuple(image.size) != (raw_width, raw_height) or not image.has_data or len(image.pixels) == 0:
            raise ValueError("Blender 未能完整解码图片，或解码尺寸与文件头不一致")
        image.alpha_mode = "STRAIGHT"
        if pack:
            image.pack()
            if image.packed_file is None:
                raise ValueError("图片未能打包到工程")
        if file_hash(path) != digest:
            raise ValueError("读取期间源图片发生变化，请重新导入")
        width, height = (raw_height, raw_width) if orientation >= 5 else (raw_width, raw_height)
        return image, {
            "source_path": str(path), "source_hash": digest, "image_width": width,
            "image_height": height, "source_orientation": orientation,
        }
    except Exception:
        if image is not None and image.users == 0:
            bpy.data.images.remove(image)
        raise
