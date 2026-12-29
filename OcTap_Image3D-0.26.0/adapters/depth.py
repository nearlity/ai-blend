"""Numeric depth decoding and immutable, verified project depth assets.

PNG decoding deliberately bypasses Blender color management. Blender is imported
only for EXR decoding, so the asset and PNG paths run in ordinary Python.
"""

from array import array
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import uuid
import zlib

from ..geometry.depth import DepthField

_VERIFIED_BYTES = OrderedDict()
_VERIFIED_BYTE_LIMIT = 16 * 1024 * 1024


def clear_asset_cache():
    _VERIFIED_BYTES.clear()


def _content_digest(path, data):
    """Reuse SHA only after comparing every byte; never trust mtime alone."""
    key = str(path)
    previous = _VERIFIED_BYTES.get(key)
    if previous is not None and previous[0] == data:
        _VERIFIED_BYTES.move_to_end(key)
        return previous[1]
    digest = hashlib.sha256(data).hexdigest()
    _VERIFIED_BYTES.pop(key, None)
    if len(data) <= _VERIFIED_BYTE_LIMIT:
        _VERIFIED_BYTES[key] = (data, digest)
        while len(_VERIFIED_BYTES) > 8 or sum(len(item[0]) for item in _VERIFIED_BYTES.values()) > _VERIFIED_BYTE_LIMIT:
            _VERIFIED_BYTES.popitem(last=False)
    return digest


MAX_PIXELS = 16 * 1024 * 1024
MAX_METADATA_BYTES = 1024 * 1024
MAX_SOURCE_BYTES = 256 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PASSES = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
           (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


def _dimensions(width, height):
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("深度宽高必须为正整数")
    if width * height > MAX_PIXELS:
        raise ValueError("深度图片总像素不得超过 16777216")
    return width * height


def _exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise ValueError("深度文件不完整或已损坏")
    return data


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)


def _unfilter(data, previous, stride, kind):
    if kind > 4:
        raise ValueError("PNG 使用无效行过滤器")
    row = bytearray(data)
    if kind == 0:
        return row
    for i in range(len(row)):
        left = row[i - stride] if i >= stride else 0
        up = previous[i]
        upper_left = previous[i - stride] if i >= stride else 0
        predictor = (left if kind == 1 else up if kind == 2 else
                     (left + up) // 2 if kind == 3 else _paeth(left, up, upper_left))
        row[i] = (row[i] + predictor) & 255
    return row


def _read_png(path):
    compressed = bytearray()
    transparency = None
    seen_idat = closed_idat = seen_palette = False
    with path.open("rb") as stream:
        if _exact(stream, 8) != PNG_SIGNATURE:
            raise ValueError("深度文件内容不是 PNG")
        if _exact(stream, 8) != b"\0\0\0\rIHDR":
            raise ValueError("PNG 缺少有效 IHDR")
        header = _exact(stream, 13)
        if struct.unpack(">I", _exact(stream, 4))[0] != zlib.crc32(b"IHDR" + header):
            raise ValueError("PNG IHDR 校验失败")
        width, height, bits, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", header)
        count = _dimensions(width, height)
        if bits not in (8, 16) or color not in (0, 2, 4, 6):
            raise ValueError("深度 PNG 仅支持 8/16 位灰度、灰度 alpha、RGB 或 RGBA")
        if compression or filtering or interlace not in (0, 1):
            raise ValueError("PNG 压缩、过滤或交错方法无效")
        for _ in range(65536):
            length, kind = struct.unpack(">I4s", _exact(stream, 8))
            if length > MAX_SOURCE_BYTES or length + 4 > path.stat().st_size - stream.tell():
                raise ValueError("PNG 数据块长度超出预算或文件范围")
            if not all(65 <= b <= 90 or 97 <= b <= 122 for b in kind) or kind[2] & 32:
                raise ValueError("PNG 数据块类型无效")
            data = _exact(stream, length)
            if struct.unpack(">I", _exact(stream, 4))[0] != zlib.crc32(data, zlib.crc32(kind)):
                raise ValueError("PNG 数据块 CRC 校验失败")
            if kind == b"IDAT":
                if closed_idat:
                    raise ValueError("PNG IDAT 数据块必须连续")
                seen_idat = True
                compressed.extend(data)
                if len(compressed) > MAX_SOURCE_BYTES:
                    raise ValueError("PNG 压缩数据超出预算")
            else:
                closed_idat = seen_idat
                if kind == b"IEND":
                    if length or not seen_idat or stream.read(1):
                        raise ValueError("PNG 结束块或末尾数据无效")
                    break
                if kind == b"tRNS":
                    if seen_idat or transparency is not None or color not in (0, 2):
                        raise ValueError("PNG 透明数据无效")
                    if length != (2 if color == 0 else 6):
                        raise ValueError("PNG 透明数据长度无效")
                    transparency = struct.unpack(">" + "H" * (length // 2), data)
                    if any(value >= (1 << bits) for value in transparency):
                        raise ValueError("PNG 透明值超出位深范围")
                elif kind == b"PLTE":
                    if seen_palette or seen_idat or color in (0, 4) or not 0 < length <= 768 or length % 3:
                        raise ValueError("PNG 调色板无效")
                    seen_palette = True
                elif not kind[0] & 32:
                    raise ValueError("PNG 出现不支持或重复的关键数据块")
        else:
            raise ValueError("PNG 数据块数量超出上限")
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color]
    stride = channels * (bits // 8)
    passes = _PASSES if interlace else ((0, 0, 1, 1),)
    layout = [(x, y, dx, dy, max(0, (width - x + dx - 1) // dx),
               max(0, (height - y + dy - 1) // dy)) for x, y, dx, dy in passes]
    expected = sum((pw * stride + 1) * ph for _, _, _, _, pw, ph in layout if pw and ph)
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed, expected + 1)
    except zlib.error as exc:
        raise ValueError("PNG 压缩数据损坏") from exc
    if len(raw) != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("PNG 解压尺寸、结束状态或数据长度不符")
    values, valid = array("f", [0.0]) * count, bytearray(count)
    offset = 0
    maximum = (1 << bits) - 1
    sample_format = ">" + ("H" if bits == 16 else "B") * channels
    for x, y, dx, dy, pw, ph in layout:
        if not pw or not ph:
            continue
        previous = bytearray(pw * stride)
        for row_index in range(ph):
            kind = raw[offset]
            offset += 1
            row = _unfilter(raw[offset:offset + pw * stride], previous, stride, kind)
            offset += pw * stride
            previous = row
            for column in range(pw):
                sample = struct.unpack_from(sample_format, row, column * stride)
                if color in (2, 6) and not sample[0] == sample[1] == sample[2]:
                    raise ValueError("RGB 深度 PNG 的三个颜色通道必须为相同灰度值")
                index = (height - 1 - y - row_index * dy) * width + x + column * dx
                is_valid = (color not in (4, 6) or sample[-1] > 0)
                if transparency is not None and sample == transparency:
                    is_valid = False
                values[index] = sample[0] / maximum if is_valid else 0.0
                valid[index] = is_valid
    if not any(valid):
        raise ValueError("深度 PNG 没有有效像素")
    return DepthField(width, height, values, valid), {
        "source_format": "PNG", "bit_depth": bits, "color_type": color,
        "normalization": "unsigned/{}".format(maximum), "interlaced": bool(interlace),
    }


def _exr_dimensions(path):
    """Read dataWindow before letting Blender allocate an EXR pixel buffer."""
    with path.open("rb") as stream:
        magic, version = struct.unpack("<II", _exact(stream, 8))
        if magic != 20000630 or version & 255 != 2 or version & ~0x1FFF:
            raise ValueError("EXR 文件头无效")
        if version & (0x800 | 0x1000):
            raise ValueError("暂不支持深层或多部件 EXR 深度")
        def cstring():
            value = bytearray()
            while stream.tell() <= MAX_METADATA_BYTES:
                byte = _exact(stream, 1)
                if byte == b"\0":
                    return bytes(value)
                value.extend(byte)
                if len(value) > 255:
                    break
            raise ValueError("EXR 属性名称或文件头超过预算")
        dimensions = None
        seen = set()
        while True:
            name = cstring()
            if not name:
                break
            kind = cstring()
            length = struct.unpack("<I", _exact(stream, 4))[0]
            if name in seen or length > MAX_METADATA_BYTES or stream.tell() + length > MAX_METADATA_BYTES:
                raise ValueError("EXR 属性重复或超过预算")
            seen.add(name)
            value = _exact(stream, length)
            if name == b"dataWindow":
                if kind != b"box2i" or length != 16:
                    raise ValueError("EXR dataWindow 无效")
                x0, y0, x1, y1 = struct.unpack("<4i", value)
                dimensions = x1 - x0 + 1, y1 - y0 + 1
                _dimensions(*dimensions)
        if dimensions is None:
            raise ValueError("EXR 缺少 dataWindow 尺寸")
        return dimensions


def _read_exr(path, minimum, maximum):
    if (not isinstance(minimum, (int, float)) or not isinstance(maximum, (int, float)) or
            not math.isfinite(minimum) or not math.isfinite(maximum) or
            not math.isfinite(maximum - minimum) or maximum <= minimum):
        raise ValueError("EXR 归一化上下限必须有限且上限大于下限")
    width, height = _exr_dimensions(path)
    import bpy
    image = None
    try:
        image = bpy.data.images.load(str(path), check_existing=False)
        image.colorspace_settings.name = "Non-Color"
        image.alpha_mode = "CHANNEL_PACKED"
        count = width * height
        if tuple(image.size) != (width, height) or not image.has_data or len(image.pixels) != count * 4:
            raise ValueError("EXR 解码尺寸或像素数与文件头不符")
        pixels = array("f", [0.0]) * (count * 4)
        image.pixels.foreach_get(pixels)
        values, valid = array("f", [0.0]) * count, bytearray(count)
        for i in range(count):
            red, green, blue, alpha = pixels[i * 4:i * 4 + 4]
            if not all(math.isfinite(value) for value in (red, green, blue, alpha)):
                continue
            if not math.isclose(red, green, rel_tol=1e-6, abs_tol=1e-6) or not math.isclose(red, blue, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("EXR 深度的 RGB 通道必须为相同灰度值")
            if not minimum <= red <= maximum:
                raise ValueError("EXR 深度超出指定归一化范围")
            if alpha > 0:
                values[i] = (red - minimum) / (maximum - minimum)
                valid[i] = 1
        if not any(valid):
            raise ValueError("EXR 深度没有有效像素")
        return DepthField(width, height, values, valid), {
            "source_format": "EXR", "normalization": "explicit-range",
            "exr_min": minimum, "exr_max": maximum,
        }
    finally:
        if image is not None:
            bpy.data.images.remove(image)


def load_depth(filepath, exr_min=0, exr_max=1):
    """Load numeric PNG/EXR or an asset manifest; rows start at bottom-left."""
    path = Path(filepath).expanduser().resolve()
    if not path.is_file():
        raise ValueError("深度文件不存在或不是普通文件")
    suffix = path.suffix.lower()
    if suffix == ".json":
        return read_depth_asset(path)
    if suffix not in (".png", ".exr"):
        raise ValueError("深度仅支持 PNG、EXR 或项目深度 JSON 清单")
    if not 0 < path.stat().st_size <= MAX_SOURCE_BYTES:
        raise ValueError("深度源文件为空或超过 256 MiB 预算")
    digest = _hash(path)
    field, metadata = _read_png(path) if suffix == ".png" else _read_exr(path, exr_min, exr_max)
    if _hash(path) != digest:
        raise ValueError("读取期间深度源文件发生变化，请重新导入")
    metadata.update(source_path=str(path), source_sha256=digest)
    return field, metadata


def _field_bytes(field):
    count = _dimensions(field.width, field.height)
    if len(field.values) != count or len(field.valid) != count:
        raise ValueError("深度值或有效区域长度与尺寸不符")
    import numpy as np
    values = np.asarray(field.values, dtype=np.float64)
    valid = (np.frombuffer(field.valid, dtype=np.uint8) if isinstance(field.valid, (bytes, bytearray))
             else np.asarray(field.valid))
    if values.shape != (count,) or valid.shape != (count,) or not np.all((valid == 0) | (valid == 1)):
        raise ValueError('有效区域只能包含 0 或 1')
    selected = valid.astype(bool)
    if np.any(selected & (~np.isfinite(values) | (values < 0.) | (values > 1.))):
        raise ValueError('有效深度值必须是 [0,1] 范围内有限数值')
    if not selected.any():
        raise ValueError("深度资产不能全部无效")
    return np.where(selected, values, 0.).astype('<f4').tobytes(), valid.astype(np.uint8).tobytes()


def write_depth_asset(field, directory, metadata=None, raw_depth=None):
    """Commit a new UUID asset directory; never change an existing asset."""
    depth, mask = _field_bytes(field)
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError("深度 metadata 必须是对象")
    if "raw_depth" in metadata:
        _validate_raw_bytes(metadata["raw_depth"], raw_depth)
    elif raw_depth is not None:
        raise ValueError("原始深度缺少清单信息")
    manifest = {
        "schema_version": 1, "width": field.width, "height": field.height,
        "dtype": "float32-le", "origin": "bottom-left",
        "depth_file": "depth.f32", "mask_file": "valid.u8",
        "depth_sha256": hashlib.sha256(depth).hexdigest(),
        "mask_sha256": hashlib.sha256(mask).hexdigest(), "metadata": metadata,
    }
    encoded = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError("深度清单超过 1 MiB 预算")
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    identity = uuid.uuid4().hex
    temporary, target = root / ("." + identity + ".tmp"), root / identity
    if target.exists():
        raise FileExistsError("深度资产 UUID 已存在")
    temporary.mkdir()  # Exclusive creation; cleanup starts only after success.
    try:
        (temporary / "depth.f32").write_bytes(depth)
        (temporary / "valid.u8").write_bytes(mask)
        if raw_depth is not None:
            (temporary / "raw_z.f32").write_bytes(raw_depth)
        (temporary / "manifest.json").write_bytes(encoded)
        from .assets import commit_staging
        commit_staging(temporary, target, root)
    except BaseException as exc:
        # This path is our freshly created UUID child, never the cache root.
        from .assets import cleanup_staging
        cleanup_staging(temporary, root, exc)
        raise
    return str((target / "manifest.json").resolve())


def _object_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("深度清单包含重复字段")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("深度清单包含非有限数值：" + value)


def _asset_file(root, name, expected, length, digest):
    if not isinstance(name, str) or name != expected:
        raise ValueError("深度资产文件名无效或包含路径穿越")
    path = root / name
    resolved = path.resolve()
    if resolved.parent != root or path.is_symlink() or not resolved.is_file():
        raise ValueError("深度资产必须是清单目录内的普通文件")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("深度资产摘要格式无效")
    if resolved.stat().st_size != length:
        raise ValueError("深度资产文件长度与尺寸不符")
    with resolved.open("rb") as stream:
        data = stream.read(length + 1)
    if len(data) != length or _content_digest(resolved, data) != digest:
        raise ValueError("深度资产文件校验失败")
    return data


def _raw_description(description):
    if (not isinstance(description, dict) or description.get("file") != "raw_z.f32" or
            description.get("dtype") != "float32-le" or description.get("origin") != "bottom-left"):
        raise ValueError("原始深度格式或文件名无效")
    return _dimensions(description.get("width"), description.get("height")) * 4


def _validate_raw_bytes(description, raw):
    length = _raw_description(description)
    if (not isinstance(raw, bytes) or len(raw) != length or
            hashlib.sha256(raw).hexdigest() != description.get("sha256")):
        raise ValueError("原始深度长度或哈希错误")


def read_raw_depth_asset(manifest, metadata):
    """Read the optional model-space depth for a durable, self-contained copy."""
    if "raw_depth" not in metadata:
        return None
    description = metadata["raw_depth"]
    length = _raw_description(description)
    return _asset_file(Path(manifest).resolve().parent, description.get("file"),
                       "raw_z.f32", length, description.get("sha256"))


def read_depth_asset(manifest, *, include_raw=False):
    """Verify payloads; schema v1 uses only depth.f32 and valid.u8 filenames.

    Numeric validity follows DepthField: finite masked values are preserved,
    nonfinite samples become invalid, and finite out-of-range values fail.
    """
    path = Path(manifest).expanduser().resolve()
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_METADATA_BYTES:
        raise ValueError("深度清单不存在、为空或超过 1 MiB")
    with path.open("rb") as stream:
        encoded = stream.read(MAX_METADATA_BYTES + 1)
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError("深度清单超过预算")
    try:
        info = json.loads(encoded.decode("utf-8"), object_pairs_hook=_object_without_duplicates,
                          parse_constant=_reject_constant)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("深度清单不是有效 UTF-8 JSON") from exc
    if (not isinstance(info, dict) or type(info.get("schema_version")) is not int or
            info.get("schema_version") != 1 or info.get("dtype") != "float32-le" or
            info.get("origin") != "bottom-left" or not isinstance(info.get("metadata"), dict)):
        raise ValueError("深度清单版本、数据类型、原点或 metadata 无效")
    width, height = info.get("width"), info.get("height")
    count = _dimensions(width, height)
    root = path.parent
    depth = _asset_file(root, info.get("depth_file"), "depth.f32", count * 4, info.get("depth_sha256"))
    mask = _asset_file(root, info.get("mask_file"), "valid.u8", count, info.get("mask_sha256"))
    values = array("f")
    values.frombytes(depth)
    if sys.byteorder != "little":
        values.byteswap()
    raw = read_raw_depth_asset(path, info["metadata"])
    result = (DepthField(width, height, values, mask), info["metadata"])
    return (*result, raw) if include_raw else result
