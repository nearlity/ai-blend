"""Blender native compression, with cheap container checks and real reader QA.

Blender 4.5's ``compress=True`` writes seekable Zstandard frames. The filesystem
check below validates that container, not its decoded contents. ``write_library``
also invokes Blender's own library reader before callers can publish the file.
Format: Blender v4.5.0 blenlib/intern/filereader_zstd.cc and
blenloader/intern/writefile.cc (official Blender source).
"""
import gzip
from pathlib import Path
import struct


def _header(value):
    legacy = (len(value) >= 12 and value[:7] == b'BLENDER' and value[7:8] in (b'_', b'-')
              and value[8:9] in (b'v', b'V') and value[9:12].isdigit())
    # Blender 5.x format 1 uses a 17-byte header, 64-bit block sizes and
    # little endian data. Keep this container check separate from real readback.
    current = (len(value) >= 17 and value[:13] == b'BLENDER17-01v'
               and value[13:17].isdigit())
    return legacy or current


def is_blend(path):
    """Recognize raw/gzip headers or structurally valid seekable Zstd containers.

    This bounded check never reads entire multi-megabyte native assets. Zstd
    contents must additionally be decoded by Blender when writing/loading them.
    """
    try:
        path = Path(path)
        size = path.stat().st_size
        with path.open('rb') as stream:
            head = stream.read(17)
            if _header(head):
                return True
            if head[:2] == b'\x1f\x8b':
                with gzip.open(path, 'rb') as decoded:
                    return _header(decoded.read(17))
            if head[:4] != b'\x28\xb5\x2f\xfd' or size < 29:
                return False
            stream.seek(-9, 2)
            count, flags, magic = struct.unpack('<IBI', stream.read(9))
            if magic != 0x8F92EAB1 or flags & 0x60 or not count:
                return False
            entry_size = 12 if flags & 0x80 else 8
            payload_size = count * entry_size + 9
            table_start = size - payload_size - 8
            if table_start < count * 8:
                return False
            stream.seek(table_start)
            if stream.read(8) != struct.pack('<II', 0x184D2A5E, payload_size):
                return False
            offset = 0
            decoded_size = 0
            for index in range(count):
                stream.seek(table_start + 8 + index * entry_size)
                compressed, decoded = struct.unpack('<II', stream.read(8))
                if compressed < 8 or offset + compressed > table_start:
                    return False
                stream.seek(offset)
                if stream.read(4) != b'\x28\xb5\x2f\xfd':
                    return False
                offset += compressed
                decoded_size += decoded
            return offset == table_start and decoded_size >= 12
    except (OSError, EOFError, ValueError, struct.error):
        return False


def write_library(path, datablocks, *, fake_user=True):
    """Write compressed native data, then let Blender decode its ID directory.

    Callers own the staging path and atomic publication. No IDs are appended by
    this check, so a successful readback cannot add objects to the current scene.
    """
    import bpy
    blocks = set(datablocks)
    tables = {'Action': 'actions', 'Object': 'objects', 'Collection': 'collections',
              'Armature': 'armatures', 'Mesh': 'meshes', 'Material': 'materials'}
    expected = {}
    for block in blocks:
        table = tables.get(block.bl_rna.identifier)
        if table is None:
            raise ValueError('不支持校验的原生数据类型: '+block.bl_rna.identifier)
        expected.setdefault(table, set()).add(block.name)
    path = Path(path)
    bpy.data.libraries.write(str(path), blocks, fake_user=fake_user, compress=True)
    if not is_blend(path):
        raise ValueError('压缩资产容器校验失败')
    with bpy.data.libraries.load(str(path), link=False) as (source, _destination):
        for table, names in expected.items():
            if not names.issubset(set(getattr(source, table))):
                raise ValueError('压缩资产回读缺少数据: '+table)
    return path
