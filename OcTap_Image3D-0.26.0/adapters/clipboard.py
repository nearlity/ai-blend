"""Bounded Windows image clipboard adapter; no Blender/AI dependencies.

PNG retains its encoded alpha. DIB with an explicit alpha mask is interpreted as
straight RGBA; the undefined high byte of ordinary 32-bit BI_RGB is ignored.
SPDX-License-Identifier: GPL-3.0-or-later
"""

import ctypes
from ctypes import wintypes
import ntpath
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import zlib


MAX_DIMENSION = 16384
MAX_PIXELS = 32 * 1024 * 1024
MAX_CLIPBOARD_BYTES = MAX_PIXELS * 8 + 1024 * 1024
MAX_FILE_LIST_BYTES = 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
CF_DIB, CF_HDROP, CF_DIBV5 = 8, 15, 17


class _NonImageFiles(ValueError):
    """A valid file clipboard carries no image; smart paste should pass it on."""


def _dimensions(width, height):
    if min(width, height) < 1:
        raise ValueError("剪贴板图片宽高必须大于零")
    if max(width, height) > MAX_DIMENSION or width * height > MAX_PIXELS:
        raise ValueError("剪贴板图片过大：单边不超过 16384 像素，总像素不超过 33554432")


def validate_png(data):
    """Check encoded structure/CRC and dimensions before Blender decodes pixels."""
    if len(data) > MAX_CLIPBOARD_BYTES:
        raise ValueError("剪贴板图片数据超过大小上限")
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("剪贴板 PNG 图片头无效")
    view = memoryview(data)
    position, count, has_pixels = 8, 0, False
    while position + 12 <= len(data) and count < 65536:
        length, kind = struct.unpack_from(">I4s", data, position)
        end = position + 12 + length
        if end > len(data):
            raise ValueError("剪贴板 PNG 数据不完整")
        payload = view[position + 8:position + 8 + length]
        crc = zlib.crc32(payload, zlib.crc32(kind)) & 0xFFFFFFFF
        if crc != struct.unpack_from(">I", data, position + 8 + length)[0]:
            raise ValueError("剪贴板 PNG 校验失败")
        if count == 0:
            if kind != b"IHDR" or length != 13:
                raise ValueError("剪贴板 PNG 缺少有效尺寸头")
            width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", payload)
            _dimensions(width, height)
            allowed = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
            if depth not in allowed.get(color, ()) or compression or filtering or interlace not in (0, 1):
                raise ValueError("剪贴板 PNG 像素格式无效")
        elif kind == b"IHDR":
            raise ValueError("剪贴板 PNG 含重复尺寸头")
        if kind == b"IDAT":
            has_pixels = True
        if kind == b"IEND":
            if length or not has_pixels:
                raise ValueError("剪贴板 PNG 缺少像素数据或结束标记无效")
            # HGLOBAL allocations may contain unused bytes after the encoded PNG.
            return bytes(view[:end])
        position, count = end, count + 1
    raise ValueError("剪贴板 PNG 数据不完整或数据块过多")


def _channel(mask):
    if not mask:
        return (0, 0)
    shift = (mask & -mask).bit_length() - 1
    maximum = mask >> shift
    if maximum & (maximum + 1):
        raise ValueError("剪贴板 DIB 颜色位掩码不连续")
    return shift, maximum


def _png_chunk(kind, payload):
    return (struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", zlib.crc32(payload, zlib.crc32(kind)) & 0xFFFFFFFF))


def dib_to_png(data):
    """Convert supported packed DIB pixels into a portable straight RGBA PNG."""
    if len(data) > MAX_CLIPBOARD_BYTES:
        raise ValueError("剪贴板图片数据超过大小上限")
    if len(data) < 40:
        raise ValueError("剪贴板 DIB 图片头不完整")
    (header_size, width, signed_height, planes, bits, compression, image_size,
     _xppm, _yppm, palette_count, _important) = struct.unpack_from("<IiiHHIIiiII", data)
    if header_size not in (40, 52, 56, 108, 124) or header_size > len(data):
        raise ValueError("剪贴板 DIB 图片头类型不受支持或已截断")
    height = abs(signed_height)
    _dimensions(width, height)
    if planes != 1 or bits not in (24, 32) or compression not in (0, 3, 6):
        raise ValueError("剪贴板 DIB 仅支持 24/32 位未压缩图片及 32 位颜色位掩码图片")
    if bits != 32 and compression != 0:
        raise ValueError("剪贴板 DIB 颜色位掩码仅支持 32 位图片")
    if palette_count > 256:
        raise ValueError("剪贴板 DIB 调色板超出支持范围")
    if header_size >= 108:
        color_space = struct.unpack_from("<I", data, 56)[0]
        if color_space in (0x4C494E4B, 0x4D424544):
            raise ValueError("剪贴板 DIB 含外部或嵌入色彩配置，请复制 PNG 图片")
    offset = header_size
    masks = (0x00FF0000, 0x0000FF00, 0x000000FF, 0)
    if compression in (3, 6):
        if header_size == 40:
            mask_count = 4 if compression == 6 else 3
            if offset + mask_count * 4 > len(data):
                raise ValueError("剪贴板 DIB 颜色位掩码不完整")
            values = struct.unpack_from("<" + "I" * mask_count, data, offset)
            masks = tuple(values) if mask_count == 4 else (*values, 0)
            offset += mask_count * 4
        else:
            values = struct.unpack_from("<III", data, 40)
            masks = (*values, struct.unpack_from("<I", data, 52)[0] if header_size >= 56 else 0)
        if not all(masks[:3]) or (compression == 6 and not masks[3]):
            raise ValueError("剪贴板 DIB 缺少必要颜色或透明度位掩码")
    elif bits == 32 and header_size >= 56:
        masks = (*masks[:3], struct.unpack_from("<I", data, 52)[0])
    used = 0
    for mask in masks:
        if used & mask:
            raise ValueError("剪贴板 DIB 颜色与透明度位掩码重叠")
        used |= mask
    channels = tuple(_channel(mask) for mask in masks)
    offset += palette_count * 4
    stride = ((width * bits + 31) // 32) * 4
    required = stride * height
    if offset + required > len(data) or (image_size and (image_size < required or offset + image_size > len(data))):
        raise ValueError("剪贴板 DIB 像素数据不完整")
    compressor = zlib.compressobj()
    encoded = bytearray()
    source = memoryview(data)
    simple = masks[:3] == (0x00FF0000, 0x0000FF00, 0x000000FF) and masks[3] in (0, 0xFF000000)
    opaque = b"\xff" * width
    for y in range(height):
        source_y = y if signed_height < 0 else height - 1 - y
        start = offset + source_y * stride
        row_source = source[start:start + width * (bits // 8)]
        row = bytearray(1 + width * 4)  # PNG filter 0.
        if simple:
            step = bits // 8
            row[1::4] = row_source[2::step]
            row[2::4] = row_source[1::step]
            row[3::4] = row_source[0::step]
            row[4::4] = row_source[3::step] if masks[3] else opaque
        else:
            for x in range(width):
                pixel = struct.unpack_from("<I", row_source, x * 4)[0]
                for c, (mask, (shift, maximum)) in enumerate(zip(masks, channels)):
                    row[1 + x * 4 + c] = (((pixel & mask) >> shift) * 255 + maximum // 2) // maximum if mask else 255
        encoded.extend(compressor.compress(row))
    encoded.extend(compressor.flush())
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", bytes(encoded)) + _png_chunk(b"IEND", b"")


def parse_hdrop(data):
    """Decode the bounded DROPFILES payload without opening any named file."""
    if len(data) < 20 or len(data) > MAX_FILE_LIST_BYTES:
        raise ValueError("剪贴板文件列表大小无效")
    offset, _x, _y, _nonclient, wide = struct.unpack_from("<IiiII", data)
    if not 20 <= offset < len(data) or wide not in (0, 1):
        raise ValueError("剪贴板文件列表头无效")
    payload = data[offset:]
    if wide and len(payload) % 2:
        raise ValueError("剪贴板文件路径不完整")
    try:
        text = payload.decode("utf-16-le" if wide else "mbcs")
    except (UnicodeError, LookupError) as exc:
        raise ValueError("剪贴板文件路径编码无效") from exc
    end = text.find("\0\0")
    if end < 0:
        raise ValueError("剪贴板文件列表不完整")
    paths = text[:end].split("\0") if end else []
    if not paths or all(ntpath.splitext(path)[1].lower() not in {".png", ".jpg", ".jpeg"}
                        for path in paths):
        raise _NonImageFiles("剪贴板文件不是 PNG/JPEG 图片")
    if len(paths) != 1:
        raise ValueError("一次只能粘贴一个本地 PNG/JPEG 文件")
    path = paths[0]
    drive, tail = ntpath.splitdrive(path)
    if len(drive) != 2 or drive[1] != ":" or not drive[0].isascii() or not drive[0].isalpha() or not tail.startswith(("\\", "/")):
        raise ValueError("仅支持本地磁盘的 PNG/JPEG 文件，不支持网络路径")
    if ntpath.splitext(path)[1].lower() not in (".png", ".jpg", ".jpeg"):
        raise ValueError("复制的文件不是 PNG/JPEG 图片")
    if ":" in tail:
        raise ValueError("剪贴板文件路径无效")
    return path


def _windows_api():
    if sys.platform != "win32":
        raise OSError("剪贴板图片粘贴目前仅支持 Windows")
    user = ctypes.WinDLL("user32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = (
        (user.OpenClipboard, [wintypes.HWND], wintypes.BOOL),
        (user.CloseClipboard, [], wintypes.BOOL),
        (user.RegisterClipboardFormatW, [wintypes.LPCWSTR], wintypes.UINT),
        (user.IsClipboardFormatAvailable, [wintypes.UINT], wintypes.BOOL),
        (user.GetClipboardData, [wintypes.UINT], wintypes.HANDLE),
        (user.GetClipboardSequenceNumber, [], wintypes.DWORD),
        (kernel.GlobalSize, [wintypes.HGLOBAL], ctypes.c_size_t),
        (kernel.GlobalLock, [wintypes.HGLOBAL], ctypes.c_void_p),
        (kernel.GlobalUnlock, [wintypes.HGLOBAL], wintypes.BOOL),
        (kernel.GetDriveTypeW, [wintypes.LPCWSTR], wintypes.UINT),
    )
    for function, arguments, result in signatures:
        function.argtypes, function.restype = arguments, result
    return SimpleNamespace(user=user, kernel=kernel)


def rgba_dib(width, height, rgba):
    """Encode bottom-up straight RGBA pixels as a DIBV5 with explicit alpha."""
    _dimensions(width, height)
    if len(rgba) != width * height * 4:
        raise ValueError('图片像素数量无效')
    header=bytearray(124)
    struct.pack_into('<IiiHHIIiiII',header,0,124,width,height,1,32,3,len(rgba),0,0,0,0)
    struct.pack_into('<IIIII',header,40,0x00ff0000,0x0000ff00,0x000000ff,0xff000000,0x73524742)
    pixels=bytearray(rgba)
    pixels[0::4],pixels[2::4]=rgba[2::4],rgba[0::4]
    return bytes(header+pixels)


def write_rgba(width, height, rgba, *, owner=None):
    data=rgba_dib(width,height,rgba)
    api=_windows_api();user,kernel=api.user,api.kernel
    for function,args,result in (
        (user.GetActiveWindow,[],wintypes.HWND),
        (user.EmptyClipboard,[],wintypes.BOOL),
        (user.SetClipboardData,[wintypes.UINT,wintypes.HANDLE],wintypes.HANDLE),
        (kernel.GlobalAlloc,[wintypes.UINT,ctypes.c_size_t],wintypes.HGLOBAL),
        (kernel.GlobalFree,[wintypes.HGLOBAL],wintypes.HGLOBAL)):
        function.argtypes,function.restype=args,result
    handle=kernel.GlobalAlloc(2,len(data))
    if not handle:raise OSError('无法分配剪贴板图片内存')
    opened=False
    try:
        pointer=kernel.GlobalLock(handle)
        if not pointer:raise OSError('无法写入剪贴板图片')
        try:ctypes.memmove(pointer,data,len(data))
        finally:kernel.GlobalUnlock(handle)
        hwnd=user.GetActiveWindow() if owner is None else owner
        if not hwnd:raise OSError('没有可用的图片复制窗口')
        opened=bool(user.OpenClipboard(hwnd))
        if not opened:raise OSError('剪贴板正被其他程序使用，请重试')
        if not user.EmptyClipboard() or not user.SetClipboardData(CF_DIBV5,handle):
            raise OSError('复制图片失败')
        handle=None  # Clipboard owns the allocation after SetClipboardData.
    finally:
        if opened:user.CloseClipboard()
        if handle:kernel.GlobalFree(handle)


def sequence_number():
    """Read only clipboard generation metadata, without opening its contents.

    Zero means unavailable (for example an inaccessible window station), not a
    valid generation on which the smart-paste shortcut may make a decision.
    """
    value = int(_windows_api().user.GetClipboardSequenceNumber())
    return value or None


class PasteRouter:
    """Conservative arbitration between system images and Blender copybuffer.

    The host supplies clipboard generations and a copybuffer stat fingerprint.
    No clipboard, filesystem or Blender access occurs in this state machine.
    """

    def __init__(self):
        self.initialized = False
        self.copy_stamp = None
        self.blocked_sequence = None
        self.pending_copy = False

    def reset(self, sequence, copy_stamp):
        self.initialized = True
        self.copy_stamp = copy_stamp
        self.blocked_sequence = None
        self.pending_copy = False

    def note_copy(self, sequence, copy_stamp):
        # Called before PASS_THROUGH. Blender writes its file afterwards and
        # normally leaves the OS clipboard unchanged. Keep this generation if
        # an external copy arrives before that file update is observed.
        self.initialized = True
        self.copy_stamp = copy_stamp
        self.blocked_sequence = sequence
        self.pending_copy = True

    def observe(self, sequence, copy_stamp):
        if not self.initialized:
            self.reset(sequence, copy_stamp)
        elif copy_stamp != self.copy_stamp:
            if copy_stamp is not None and not self.pending_copy:
                # Menu/search copies bypass Ctrl+C. If both sources change
                # within one observer interval their order is unknowable;
                # protect native object paste. Force image paste remains free.
                self.blocked_sequence = sequence
            self.pending_copy = False
            self.copy_stamp = copy_stamp

    def allows_image(self, sequence, copy_stamp):
        self.observe(sequence, copy_stamp)
        return sequence is not None and sequence != self.blocked_sequence


def _read_native():
    api = _windows_api()
    user, kernel = api.user, api.kernel
    png_formats = [user.RegisterClipboardFormatW(name) for name in ("PNG", "image/png")]
    formats = [(value, "png") for value in png_formats if value]
    formats.extend(((CF_DIBV5, "dib"), (CF_DIB, "dib"), (CF_HDROP, "file")))
    if not user.OpenClipboard(None):
        raise OSError("剪贴板暂时被其他程序占用，请稍后再粘贴")
    try:
        for format_id, kind in formats:
            if not user.IsClipboardFormatAvailable(format_id):
                continue
            handle = user.GetClipboardData(format_id)
            if not handle:
                raise OSError("无法读取剪贴板图片数据，请重新复制图片")
            size = kernel.GlobalSize(handle)
            limit = MAX_FILE_LIST_BYTES if kind == "file" else MAX_CLIPBOARD_BYTES
            if not 0 < size <= limit:
                raise ValueError("剪贴板图片或文件列表数据超过大小上限或为空")
            pointer = kernel.GlobalLock(handle)
            if not pointer:
                raise OSError("无法锁定剪贴板图片数据，请重新复制图片")
            try:
                # Clipboard owns the handle. Copy before unlock/close; never free it.
                data = ctypes.string_at(pointer, size)
            finally:
                kernel.GlobalUnlock(handle)
            return kind, data
        return None
    finally:
        user.CloseClipboard()


def read_image():
    """Return {'kind':'png','data':bytes}, {'kind':'file','path':str}, or None.

    Reads only PNG, DIB and file-list formats on explicit invocation. It never
    reads text/URLs, alters the clipboard, downloads content, or starts a worker.
    """
    result = _read_native()
    if result is None:
        return None
    kind, data = result
    if kind == "png":
        return {"kind": "png", "data": validate_png(data)}
    if kind == "dib":
        return {"kind": "png", "data": dib_to_png(data)}
    try:
        path = parse_hdrop(data)
    except _NonImageFiles:
        return None
    drive_type = _windows_api().kernel.GetDriveTypeW(ntpath.splitdrive(path)[0] + "\\")
    if drive_type not in (2, 3, 5, 6):
        raise ValueError("仅支持可用的本地磁盘图片，不支持网络磁盘")
    if not Path(path).is_file():
        raise ValueError("复制的图片文件不存在或不是普通文件")
    return {"kind": "file", "path": path}
