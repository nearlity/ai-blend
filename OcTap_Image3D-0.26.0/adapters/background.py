"""Validate and persist RGBA results without importing AI dependencies."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import uuid

from .depth import _object_without_duplicates, _reject_constant
from .assets import commit_staging, cleanup_staging


def _png(root, name, expected, digest, size=None):
    if name != expected:
        raise ValueError("去背景资产文件名无效")
    path = root / name
    if path.is_symlink() or path.resolve().parent != root or not path.is_file():
        raise ValueError("去背景资产必须位于清单目录内")
    if not 33 <= path.stat().st_size <= 256 * 1024 * 1024:
        raise ValueError("去背景图片大小超限")
    with path.open("rb") as stream:
        header = stream.read(33)
        stream.seek(0)
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if not isinstance(digest, str) or actual != digest:
        raise ValueError("去背景图片哈希错误")
    if header[:16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR":
        raise ValueError("去背景结果不是 PNG")
    width, height = struct.unpack(">II", header[16:24])
    if min(width, height) < 1 or width * height > 16777216 or (size and (width, height) != size):
        raise ValueError("去背景图片尺寸无效")
    return path


def read_background_asset(manifest):
    path = Path(manifest).resolve()
    if not path.is_file() or not 0 < path.stat().st_size <= 1024 * 1024:
        raise ValueError("去背景清单缺失或大小超限")
    info = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object_without_duplicates,
                      parse_constant=_reject_constant)
    if (not isinstance(info, dict) or type(info.get("schema_version")) is not int or
            info["schema_version"] != 1 or info.get("kind") != "background" or
            info.get("origin") != "top-left" or not isinstance(info.get("metadata"), dict)):
        raise ValueError("去背景清单格式不兼容")
    width, height = info.get("width"), info.get("height")
    if type(width) is not int or type(height) is not int or min(width, height) < 1 or width * height > 16777216:
        raise ValueError("去背景清单尺寸超限")
    for key in ("rgba", "alpha"):
        _png(path.parent, info.get(key + "_file"), key + ".png", info.get(key + "_sha256"), (width, height))
    previews = info.get("previews", {})
    if not isinstance(previews, dict) or set(previews) != {"black", "white", "checker"}:
        raise ValueError("去背景预览不完整")
    for key, preview in previews.items():
        if not isinstance(preview, dict):
            raise ValueError("去背景预览格式无效")
        _png(path.parent, preview.get("file"), "preview_" + key + ".png", preview.get("sha256"))
    return info


def persist_background_asset(manifest, directory):
    source = Path(manifest).resolve()
    info = read_background_asset(source)
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    identity = uuid.uuid4().hex
    target, temporary = root / identity, root / ("." + identity + ".tmp")
    if target.exists():
        raise FileExistsError("去背景资产 UUID 已存在")
    temporary.mkdir()
    try:
        for name in ("rgba.png", "alpha.png", "preview_black.png", "preview_white.png", "preview_checker.png"):
            shutil.copyfile(source.parent / name, temporary / name)
        (temporary / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        read_background_asset(temporary / "manifest.json")
        commit_staging(temporary, target, root)
    except BaseException as exc:
        cleanup_staging(temporary, root, exc)
        raise
    return target / "manifest.json"
