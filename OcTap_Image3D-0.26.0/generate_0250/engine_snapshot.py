"""Publish a complete engine script directory beside its resource root."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

IGNORED = {"wheels", "_shim", "__pycache__"}

def inventory(directory):
    result = {}
    for parent, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in IGNORED and not d.startswith(".")]
        for name in files:
            if name.startswith(".") or name.endswith((".pyc", ".pyo")):
                continue
            path = Path(parent, name)
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            result[path.relative_to(directory).as_posix()] = digest.digest()
    return result


def prepare(source, root, name):
    source, root = Path(source) / name, Path(root)
    expected = inventory(source)
    if not expected:
        raise OSError("插件缺少引擎脚本：" + name)
    installed = root / name
    if installed.is_dir() and inventory(installed) == expected:
        return installed
    digest = hashlib.sha256()
    for relative, value in sorted(expected.items()):
        digest.update(relative.encode("utf8") + b"\0" + value)
    # Engine scripts resolve models and Python relative to their parent.
    # Keep snapshots directly under the resource root. Running workers can
    # continue to use the previous directory while another process upgrades.
    target = root / (".octap-" + name + "-" + digest.hexdigest()) if installed.exists() else installed
    if target.exists():
        if inventory(target) != expected:
            raise OSError("已有引擎快照不完整：" + str(target))
        return target
    with tempfile.TemporaryDirectory(prefix=".octap-stage-", dir=root) as temp:
        stage = Path(temp, name)
        for relative in expected:
            dst = stage / relative
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / relative, dst)
        if inventory(stage) != expected:
            raise OSError("引擎暂存文件校验失败：" + name)
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir() or inventory(target) != expected:
                raise
    return target
