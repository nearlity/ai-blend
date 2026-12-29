"""Independent, pinned Windows CP311 MoGe-3 provisioning; never imports torch.

The installed badge describes files, not a successful CUDA inference. No legacy
ONNX environment is adopted or changed, and Pro never selects another model.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import subprocess
import time
import urllib.request
import uuid
import zipfile

try:
    from . import prepare as common
except ImportError:
    import prepare as common

HERE = Path(__file__).resolve().parent
OWNER = "image-scene-builder-moge3-runtime-v1"
PROVIDER = "PyTorchCUDA"
BUNDLE_FORMAT = "isb-moge3-runtime-bundle-1"
MAX_MANIFEST = 65536
MAX_BUNDLE_BYTES = 12 * 1024 ** 3
_VERIFIED = {}


def _read(path, limit=262144):
    _no_links(path)
    return common._read_json(path, limit=limit)


def _no_links(path):
    for part in (Path(path), *Path(path).parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise RuntimeError("Pro 环境不允许符号链接或重解析目录")


def _relative(value):
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or "\0" in value or value.startswith("/")
            or any(p in ("", ".", "..") for p in value.split("/"))):
        raise RuntimeError("Pro 包含无效相对路径")
    return PurePosixPath(value)


def catalog():
    return _read(HERE / "moge3_catalog.json")


def model_spec():
    return catalog()["model"]


def catalog_for_root(root=None):
    data = catalog()
    # Only small bundled metadata is hashed here, never installed model bodies.
    hashes = []
    for name in ("moge3_catalog.json", "moge3_requirements.lock"):
        path = HERE / name
        _no_links(path)
        if path.stat().st_size > 262144:
            raise RuntimeError("Pro 锁文件过大")
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    result = data, *hashes
    if root is not None and (Path(root) / ".isb-runtime.json").exists():
        if _read(Path(root) / ".isb-runtime.json") != _marker(result):
            raise RuntimeError("目标不是当前 Pro 独立环境，拒绝修改")
    return result


def _marker(info):
    return {"schema_version": 1, "owner": OWNER,
            "catalog_sha256": info[1], "requirements_sha256": info[2]}


def _root(root, create=False):
    root = Path(root).absolute()
    _no_links(root)
    info = catalog_for_root(root)
    marker = _marker(info)
    if create:
        root.mkdir(parents=True, exist_ok=True)
        if not any(root.iterdir()):
            with (root / ".isb-runtime.json").open("x", encoding="utf-8") as stream:
                json.dump(marker, stream)
    if not root.is_dir() or _read(root / ".isb-runtime.json") != marker:
        raise RuntimeError("Pro 环境尚未准备，或目录不属于本插件")
    return root, info[0], marker


def artifacts(data=None):
    """Fixed archive members; shared by installer and offline builder."""
    data = data or catalog()
    yield "python/" + data["python_runtime"]["filename"], data["python_runtime"]
    for item in data["dependencies"]:
        yield "wheels/" + item["wheel"], item
    for item in data["sources"]:
        yield "sources/" + item["filename"], item
    model = data["model"]
    yield "models/" + model["filename"], model


def _model_path(root, data):
    m = data["model"]
    return root / "models" / (m["id"] + "-" + m["revision"]) / m["filename"]


def _check_file(path, spec, full=False, cancel=lambda: False, on_chunk=None):
    _no_links(path)
    if not path.is_file() or path.stat().st_size != spec["size"]:
        raise RuntimeError("Pro 文件缺失或大小不匹配：" + path.name)
    if full:
        identity = common._file_identity(path)
        key = (str(path), tuple(identity.values()), spec["sha256"])
        # Explicit verification never trusts cached hashes.
        if common._sha256(path, cancel, on_chunk) != spec["sha256"]:
            _VERIFIED.pop(key, None)
            raise RuntimeError("Pro 文件 SHA256 不匹配：" + path.name)
        _VERIFIED[key] = True


def _verify_file(path, spec, full=False, cancel=lambda: False, on_chunk=None):
    _check_file(path, spec)
    identity = common._file_identity(path)
    key = (str(path), tuple(identity.values()), spec["sha256"])
    if full or key not in _VERIFIED:
        _check_file(path, spec, full=True, cancel=cancel, on_chunk=on_chunk)


def _installed_files(root, data):
    for relative, spec in data["python_runtime"]["required_files"].items():
        yield root / "python" / str(_relative(relative)), spec
    for source in data["sources"]:
        for relative, spec in source["files"].items():
            yield root / "sources" / source["id"] / str(_relative(relative)), spec
    yield _model_path(root, data), data["model"]


def _environment_record(root, data, marker):
    state = _read(root / "environment.json")
    versions = {d["name"]: d["version"] for d in data["dependencies"]}
    if (state.get("versions") != versions or state.get("provider") != PROVIDER
            or state.get("catalog_sha256") != marker["catalog_sha256"]
            or state.get("requirements_sha256") != marker["requirements_sha256"]):
        raise RuntimeError("Pro 依赖记录与锁文件不匹配")
    python = root / "venv/Scripts/python.exe"
    _no_links(python)
    if not python.is_file():
        raise RuntimeError("缺少 Pro 独立 Python")
    _venv_config(root)
    return state


def _venv_config(root):
    cfg = root / "venv/pyvenv.cfg"
    _no_links(cfg)
    if not cfg.is_file() or cfg.stat().st_size > 65536:
        raise RuntimeError("缺少 Pro venv 配置")
    values = dict(line.split("=", 1) for line in cfg.read_text(encoding="utf-8").splitlines() if "=" in line)
    values = {k.strip(): v.strip() for k, v in values.items()}
    if (values.get("include-system-site-packages", "").lower() != "false"
            or Path(values.get("home", "")).resolve() != (root / "python/tools").resolve()):
        raise RuntimeError("Pro venv 必须由包内 Python 创建且禁止系统 site-packages")


def verify_runtime(root, full=False, depth_model="pro", *, progress=lambda *_: None, cancel=lambda: False):
    if depth_model != "pro":
        raise ValueError("Pro 仅支持显式 MoGe-3 模型，不允许回退")
    root, data, marker = _root(root)
    state = _environment_record(root, data, marker)
    files=list(_installed_files(root, data))
    total=sum(spec["size"] for _,spec in files)
    completed=0
    last=time.monotonic()
    def advance(size):
        nonlocal completed,last
        completed+=size
        now=time.monotonic()
        if now-last>=.3 or completed==total:
            progress("verify_runtime", {"completed":completed, "total":total})
            last=now
    if full:
        progress("verify_runtime", {"completed":0,"total":total})
    for path, spec in files:
        common._cancelled(cancel)
        _verify_file(path, spec, full=full, cancel=cancel, on_chunk=advance if full else None)
    if full:
        progress("import_check", {"detail":"检查独立 Python 和 CUDA 依赖"})
        _probe_environment(root, data, progress, cancel)
    model = data["model"]
    return {"ready": True, "runtime_root": str(root), "python": str(root / "venv/Scripts/python.exe"),
            "model_path": str(_model_path(root, data)), "model_id": model["id"],
            "model_revision": model["revision"], "model_sha256": model["sha256"],
            "provider": PROVIDER, "versions": state["versions"],
            "source_paths": [str(root / "sources" / s["id"]) for s in data["sources"]],
            "catalog_sha256": marker["catalog_sha256"], "requirements_sha256": marker["requirements_sha256"],
            "python_version": state.get("python_version"), "verified_at": state.get("verified_at"),
            "cuda_inference_verified": False}


def metadata_status(root):
    """Bounded JSON, file size and link checks only; no hashes/imports/processes."""
    root = Path(root).absolute()
    issues, state = [], "missing"
    try:
        data, cat_hash, lock_hash = catalog_for_root()
        marker = _read(root / ".isb-runtime.json")
        if marker != _marker((data, cat_hash, lock_hash)):
            raise RuntimeError("目标不是 Pro 独立环境")
        env = _read(root / "environment.json")
        if env.get("catalog_sha256") != marker.get("catalog_sha256") or env.get("requirements_sha256") != marker.get("requirements_sha256"):
            raise RuntimeError("Pro 环境记录不匹配")
        _environment_record(root, data, marker)
        for path, spec in _installed_files(root, data):
            _check_file(path, spec)
        state = "installed"
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        issues.append(str(exc))
        state = "invalid" if (root / ".isb-runtime.json").exists() else "missing"
    return {"runtime_root": str(root), "python": str(root / "venv/Scripts/python.exe"),
            "provider": PROVIDER, "scan_kind": "metadata_and_file_size",
            "depth": {"state": state, "installed": state == "installed", "verified": False,
                      "issues": issues, "label": {"missing": "未准备", "invalid": "需要检查", "installed": "已安装（执行时校验）"}[state],
                      "verified_at": None}}


def _zip_manifest(archive):
    names = archive.namelist()
    if len(names) != len(set(names)) or names.count("manifest.json") != 1:
        raise RuntimeError("Pro 离线包有重复或缺失清单")
    info = archive.getinfo("manifest.json")
    if info.file_size > MAX_MANIFEST or stat.S_ISLNK(info.external_attr >> 16):
        raise RuntimeError("Pro 离线包清单无效")
    value = json.loads(archive.read(info))
    if not isinstance(value, dict):
        raise RuntimeError("Pro 离线包清单必须是对象")
    return value


def is_moge3_bundle(path):
    _no_links(path)
    with zipfile.ZipFile(path) as archive:
        return _zip_manifest(archive).get("format") == BUNDLE_FORMAT


def bundle_manifest(data=None):
    data = data or catalog()
    _, cat_hash, lock_hash = catalog_for_root()
    return {"format": BUNDLE_FORMAT, "provider": PROVIDER, "platform": data["platform"],
            "python_minor": 11, "catalog_sha256": cat_hash, "requirements_sha256": lock_hash,
            "artifacts": {name: {"size": spec["size"], "sha256": spec["sha256"]} for name, spec in artifacts(data)}}


def _validate_bundle(archive, data):
    if _zip_manifest(archive) != bundle_manifest(data):
        raise RuntimeError("Pro 离线包与当前完整锁不匹配")
    expected = set(bundle_manifest(data)["artifacts"]) | {"manifest.json", "LICENSES.txt"}
    if set(archive.namelist()) != expected:
        raise RuntimeError("Pro 离线包文件清单不完整或包含未知文件")
    for name, spec in artifacts(data):
        item = archive.getinfo(name)
        if item.file_size != spec["size"] or stat.S_ISLNK(item.external_attr >> 16):
            raise RuntimeError("Pro 离线包文件大小或类型不匹配")


def _download(path, spec, progress, cancel):
    if path.exists():
        _check_file(path, spec, full=True, cancel=cancel)
        return
    _no_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    try:
        digest, received, last = hashlib.sha256(), 0, 0.
        request = urllib.request.Request(spec["url"], headers={"User-Agent": "ImageSceneBuilder", "Accept-Encoding": "identity"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("xb") as output:
            if response.status != 200 or not response.url.startswith("https://"):
                raise RuntimeError("Pro 下载响应无效")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != spec["size"]:
                raise RuntimeError("Pro 下载长度不匹配")
            while chunk := response.read(1024 * 1024):
                common._cancelled(cancel)
                received += len(chunk)
                if received > spec["size"]:
                    raise RuntimeError("Pro 下载超过预期大小")
                output.write(chunk)
                digest.update(chunk)
                if time.monotonic() - last > .5:
                    progress("download", {"detail": path.name, "completed": received, "total": spec["size"]})
                    last = time.monotonic()
            output.flush()
            os.fsync(output.fileno())
        common._cancelled(cancel)
        if received != spec["size"] or digest.hexdigest() != spec["sha256"]:
            raise RuntimeError("Pro 下载大小或 SHA256 不匹配")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _extract_tree(archive_path, destination, prefix="", expected=None, cancel=lambda: False):
    """Extract fixed upstream archives without traversal, links or silent replacement."""
    _no_links(destination)
    with zipfile.ZipFile(archive_path) as archive:
        files = {}
        for item in archive.infolist():
            name = item.filename.rstrip("/")
            _relative(name)
            if stat.S_ISLNK(item.external_attr >> 16):
                raise RuntimeError("Pro 源码包不允许链接")
            if item.is_dir():
                continue
            if prefix:
                if not name.startswith(prefix + "/"):
                    raise RuntimeError("Pro 源码包路径前缀不匹配")
                name = name[len(prefix) + 1:]
            if name.casefold() in {n.casefold() for n in files}:
                raise RuntimeError("Pro 源码包包含重复路径")
            files[name] = item
        if expected is not None and set(files) != set(expected):
            raise RuntimeError("Pro 源码文件集不匹配")
        for name, item in files.items():
            common._cancelled(cancel)
            target = destination / str(_relative(name))
            _no_links(target)
            spec = expected.get(name) if expected is not None else None
            if target.exists():
                if spec:
                    _check_file(target, spec, full=True, cancel=cancel)
                elif common._sha256(target, cancel) != hashlib.sha256(archive.read(item)).hexdigest():
                    raise RuntimeError("已有 Pro Python 文件损坏，拒绝覆盖")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".part")
            try:
                with archive.open(item) as source, temporary.open("xb") as output:
                    while block := source.read(1024 * 1024):
                        common._cancelled(cancel)
                        output.write(block)
                if spec:
                    _check_file(temporary, spec, full=True, cancel=cancel)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)


def _run(root, command, progress, cancel, stage, timeout=1800):
    # Never inherit Blender's TMP pointing at a synced checkout.
    temporary = root / "cache/temp"
    _no_links(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    env = common._environment()
    env.update(TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary),
               PIP_CACHE_DIR=str(root / "cache/pip"), HF_HUB_OFFLINE="1")
    process = subprocess.Popen([str(p) for p in command], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        text=True, encoding="utf-8", errors="replace")
    start = last = time.monotonic()
    try:
        while True:
            common._cancelled(cancel)
            if time.monotonic() - start > timeout:
                raise RuntimeError("Pro " + stage + " 超时")
            try:
                output, _ = process.communicate(timeout=.2)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() - last > 5:
                    progress(stage, {"elapsed_seconds": round(time.monotonic() - start, 1)})
                    last = time.monotonic()
        if process.returncode:
            raise RuntimeError("Pro " + stage + " 失败：" + output[-6000:])
        return output
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def _probe_environment(root, data, progress, cancel):
    python = root / "venv/Scripts/python.exe"
    _no_links(python)
    names = [d["name"] for d in data["dependencies"]]
    query = ("import sys,json,importlib.metadata as m,torch,torchvision,triton,cv2,scipy,PIL; "
             f"print(json.dumps({{'versions':{{n:m.version(n) for n in {names!r}}},"
             "'python_version':sys.version,'cuda_build':torch.version.cuda,'prefix':sys.prefix}))")
    state = json.loads(_run(root, [python, "-I", "-B", "-c", query], progress, cancel, "import_check", 180))
    if (state["versions"] != {d["name"]: d["version"] for d in data["dependencies"]}
            or state["cuda_build"] != data["cuda"] or Path(state["prefix"]).resolve() != (root / "venv").resolve()):
        raise RuntimeError("Pro Python/CUDA 依赖与锁文件不匹配")
    return state


def _install_environment(root, data, progress, cancel, force=False):
    python = root / "venv/Scripts/python.exe"
    _no_links(root / "venv")
    _no_links(python)
    _no_links(root / "venv/pyvenv.cfg")
    if (root / "venv/pyvenv.cfg").exists():
        _venv_config(root)
    # venv creates python.exe before ensurepip finishes. Re-running its owned
    # creation is safe and repairs cancellation during that first bootstrap.
    _run(root, [root / "python/tools/python.exe", "-I", "-B", "-m", "venv", "--copies", root / "venv"], progress, cancel, "create_venv", 180)
    requirements = root / ".offline-requirements.txt"
    _no_links(requirements)
    requirements.write_text(common._requirements(data["dependencies"], offline=True), encoding="utf-8")
    try:
        _run(root, [python, "-I", "-B", "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
                   "--no-cache-dir", "--only-binary=:all:", "--require-hashes", "--no-deps", "--no-index",
                   "--find-links", root / "downloads/wheels", *(["--force-reinstall"] if force else []),
                   "-r", requirements], progress, cancel, "install_dependencies")
    finally:
        requirements.unlink(missing_ok=True)
    _run(root, [python, "-I", "-B", "-m", "pip", "check"], progress, cancel, "pip_check", 120)
    return _probe_environment(root, data, progress, cancel)


def _check_platform():
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("Pro 安装只支持 Windows x64")


def prepare_runtime(root, progress=lambda stage, detail: None, cancel=lambda: False,
                    allow_network=False, force_reinstall=False, profile=None,
                    high_depth=False, bundle=None, upscale=False):
    if profile not in (None, "cuda") or high_depth or upscale:
        raise ValueError("Pro 仅准备独立 MoGe-3 CUDA 环境")
    common._cancelled(cancel)
    if not bundle and not allow_network:
        if force_reinstall:
            raise ValueError("Pro 修复需要联网或明确提供离线包")
        return verify_runtime(root, full=True, progress=progress, cancel=cancel)
    _check_platform()
    data = catalog()
    archive = None
    if bundle:
        path = Path(bundle)
        _no_links(path)
        if not path.is_absolute() or not path.is_file() or path.stat().st_size > MAX_BUNDLE_BYTES:
            raise RuntimeError("请选择有效的 Pro 离线包")
        archive = zipfile.ZipFile(path)
        try:
            _validate_bundle(archive, data)
        except Exception:
            archive.close()
            raise
    try:
        root, data, marker = _root(root, create=True)
        with common._prepare_lock(root):
            if not force_reinstall:
                try:
                    return verify_runtime(root, full=True, progress=progress, cancel=cancel)
                except common.CancelledError:
                    raise
                except (OSError, ValueError, RuntimeError, KeyError):
                    pass
            # Full archives + expanded torch + temporary wheel extraction.
            needed = sum(s["size"] for _, s in artifacts(data)) * 3
            if shutil.disk_usage(root).free < needed:
                raise RuntimeError(f"Pro 安装需要约 {needed / 1024**3:.1f} GiB 可用空间")
            for name, spec in artifacts(data):
                target = root / "downloads" / name
                progress("prepare_file", {"detail": name, "total": spec["size"]})
                if target.exists():
                    _check_file(target, spec, full=True, cancel=cancel)
                elif archive:
                    _no_links(target)
                    common._extract_verified(archive, name, target, spec["size"], spec["sha256"], cancel)
                else:
                    _download(target, spec, progress, cancel)
            progress("extract_python", {"detail": "Python 3.11（含编译头文件）"})
            _extract_tree(root / "downloads/python" / data["python_runtime"]["filename"], root / "python", cancel=cancel)
            for source in data["sources"]:
                progress("extract_source", {"detail": source["id"]})
                _extract_tree(root / "downloads/sources" / source["filename"], root / "sources" / source["id"],
                              source["archive_prefix"], source["files"], cancel)
            target = _model_path(root, data)
            progress("verify_model", {"detail": data["model"]["id"]})
            if not target.exists():
                _no_links(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".part")
                try:
                    with (root / "downloads/models" / data["model"]["filename"]).open("rb") as source, temporary.open("xb") as output:
                        while block := source.read(1024 * 1024):
                            common._cancelled(cancel)
                            output.write(block)
                    _check_file(temporary, data["model"], full=True, cancel=cancel)
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
            _check_file(target, data["model"], full=True, cancel=cancel)
            state = _install_environment(root, data, progress, cancel, force_reinstall)
            common._cancelled(cancel)
            state.update(marker, provider=PROVIDER, verified_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
            common._atomic_json(root / "environment.json", state)
            result = verify_runtime(root, full=True, progress=progress, cancel=cancel)
            progress("ready", {"model_id": result["model_id"], "provider": PROVIDER})
            return result
    finally:
        if archive:
            archive.close()
